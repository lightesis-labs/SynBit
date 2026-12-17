"""Nhân ma trận số nguyên nhỏ (int8, int4) -> int32: tensor core CUDA (sm_80+), ma trận hợp tác Vulkan, dot4, NumPy.

Phép tính là số nguyên nên cộng theo thứ tự nào cũng ra cùng kết quả: mọi đường cho CÙNG từng giá trị với
NumPy (cả khi tràn int32, đều cuốn vòng). Vì vậy đây là đường mặc định, không phải lựa chọn làm đổi kết quả.
"auto" thử tensor core, rồi Vulkan, rồi chương trình SynBit dùng dot4 (CPU/Vulkan/CUDA), rồi NumPy.

    from synbit.int8_matmul import matmul_int8, matmul_int4, Weights
    c = matmul_int8(a, b)        # a: (M, K) int8, b: (K, N) int8 -> (M, N) int32
    c = matmul_int4(a, b)        # giá trị trong [-8, 7]: tensor core 4 bit, nhanh gần gấp đôi
    with Weights(b) as w:        # giữ B trên card, mỗi lần chỉ gửi A lên
        c = w.matmul(a)
    y = matmul_int8(a, b, requant=Requant(mult, shift, bias))   # ra int8 ngay trên card (tải về 1/4)
    c = matmul_int8(a, b, verify=True)                          # kiểm Freivalds, sai thì ResultMismatch
    w = Weights(prune_2_4(b), sparse=True)                      # trọng số 2:4: tensor core bỏ qua số 0

Tensor core: mỗi khối 256 luồng tính một ô 128 x 128 (hay 64 x 128 khi số ô không đủ lấp đầy card một lượt)
qua vùng nhớ chung, nạp trước tầng K kế tiếp bằng cp.async trong lúc nhân tầng này; mỗi warp dùng
mma.m16n8k32.s8 (int8) hay mma.m16n8k64.s4 (int4, cùng một khuôn nhân), trọng số 2:4 dùng mma.sp. Đệm số 0,
chuyển vị B và gói 4 bit làm ngay trên card. Nhân kiểm độ dài từng vùng nhớ một lần ở đầu: sai thì ghi mã
lỗi 1 và không đọc/ghi; giá trị int4 ngoài khoảng ghi mã 2. Vùng nhớ trên card chỉ lớn lên và được dùng lại
giữa các lần gọi (release_buffers() trả hết). Vulkan (rust/src/coop.rs) tự chọn cỡ ô theo card và cỡ kết quả (tune_coop,
ghi nhớ theo tên card và lớp cỡ kết quả; ép bằng SYNBIT_COOP_TILE). Bản f16 (lựa chọn bật khi chạy) ở f16_matmul.py.
Tài liệu: docs/INT8_MATMUL.md.
"""
import ctypes as C
import threading

import numpy as np

MIN_ARCH = 80
MAX_BYTES = 1 << 31          # mỗi vùng nhớ dưới 2 GiB: chỉ số 32 bit đủ dùng

_COMMON = r"""
#define P 20   // số từ 32 bit mỗi hàng trong vùng nhớ chung cho 16 từ dữ liệu (thêm 4: không đụng ngăn nhớ)

// Nạp trước 16 byte từ bộ nhớ chính vào vùng nhớ chung, không giữ luồng chờ (sm_80+). Đi qua bộ đệm L1 (.ca):
// các khối cạnh nhau trên cùng SM đọc chung hàng; bỏ qua L1 (.cg) chậm hơn ~40% ở 4096^3 (RTX 4070).
__device__ __forceinline__ void cp16(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
               :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// Nơi ghi kết quả M x N: int32 vào C (nếu có) và/hoặc int8 đã lượng tử lại vào Y (nếu có).
// Lượng tử lại theo cột n với Q[3n..3n+2] = bias, mult, shift: s = c + bias (cuốn vòng int32),
// y = kẹp((s * mult + 2^(shift-1)) >> shift, lo, hi), tính bằng int64 nên không tràn (|s * mult| <= 2^62).
struct Out {
  int* C; signed char* Y; const int* Q; int lo, hi; unsigned M, N; int* status;
};

__device__ bool out_fits(const Out& o, unsigned long long lenC, unsigned long long lenY, unsigned long long lenQ) {
  unsigned long long n = (unsigned long long)o.M * o.N;
  return (o.C || o.Y) && (!o.C || n <= lenC) && (!o.Y || (n <= lenY && 3ull * o.N <= lenQ && o.lo <= o.hi));
}

__device__ __forceinline__ void put(const Out& o, unsigned r, unsigned col, int v) {
  if (r >= o.M || col >= o.N) return;
  unsigned long long i = (unsigned long long)r * o.N + col;
  if (o.C) o.C[i] = v;
  if (o.Y) {
    const int* q = o.Q + 3ull * col;
    unsigned shift = (unsigned)q[2];
    if (shift > 62) { atomicExch(o.status, 1); return; }
    long long p = (long long)(int)((unsigned)v + (unsigned)q[0]) * q[1] + (shift ? 1ll << (shift - 1) : 0ll);
    long long y = p >> shift;
    o.Y[i] = (signed char)(y < o.lo ? o.lo : y > o.hi ? o.hi : y);
  }
}

#define OUT_ARGS int* C, signed char* Y, const int* Q, int lo, int hi, unsigned M, unsigned N, unsigned Mp, \
                 unsigned Np, unsigned Kp, unsigned long long lenA, unsigned long long lenB, \
                 unsigned long long lenC, unsigned long long lenY, unsigned long long lenQ, int* status
#define OUT_MAKE Out o = {C, Y, Q, lo, hi, M, N, status}; bool fits = out_fits(o, lenC, lenY, lenQ);

"""

_SOURCE = _COMMON + r"""
__device__ signed char fetch(const signed char* src, unsigned sr, unsigned sc, unsigned r, unsigned c, int transpose) {
  if (transpose) return (r < sc && c < sr) ? src[(unsigned long long)c * sc + r] : 0;
  return (r < sr && c < sc) ? src[(unsigned long long)r * sc + c] : 0;
}

__device__ bool prep_fits(unsigned sr, unsigned sc, unsigned dr, unsigned dc, int transpose,
                          unsigned long long lens, unsigned long long lend, unsigned long long n) {
  return (unsigned long long)sr * sc <= lens && n <= lend && (transpose ? (sc <= dr && sr <= dc) : (sr <= dr && sc <= dc));
}

// Chép src (sr x sc, byte) vào dst (dr x dc), đệm 0; transpose thì dst[r][c] = src[c][r].
extern "C" __global__ void i8prep(const signed char* src, signed char* dst, unsigned sr, unsigned sc,
                                  unsigned dr, unsigned dc, int transpose, unsigned long long lens,
                                  unsigned long long lend, int* status) {
  unsigned long long n = (unsigned long long)dr * dc;
  if (!prep_fits(sr, sc, dr, dc, transpose, lens, lend, n)) { atomicExch(status, 1); return; }
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = fetch(src, sr, sc, (unsigned)(i / dc), (unsigned)(i % dc), transpose);
}

// Như i8prep nhưng gói hai số 4 bit vào một byte (cột chẵn ở nửa thấp); dc chẵn, lend tính bằng byte.
// Giá trị ngoài [-8, 7] thì ghi mã lỗi 2.
extern "C" __global__ void i4prep(const signed char* src, unsigned char* dst, unsigned sr, unsigned sc,
                                  unsigned dr, unsigned dc, int transpose, unsigned long long lens,
                                  unsigned long long lend, int* status) {
  unsigned long long n = (unsigned long long)dr * (dc / 2);
  if ((dc & 1) || !prep_fits(sr, sc, dr, dc, transpose, lens, lend, n)) { atomicExch(status, 1); return; }
  unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned r = (unsigned)(i / (dc / 2)), c = (unsigned)(i % (dc / 2)) * 2;
  int lo = fetch(src, sr, sc, r, c, transpose), hi = fetch(src, sr, sc, r, c + 1, transpose);
  if (lo < -8 || lo > 7 || hi < -8 || hi > 7) atomicExch(status, 2);
  dst[i] = (unsigned char)((lo & 15) | ((hi & 15) << 4));
}

// C (M x N) = A (Mp x Kp) * Bt (Np x Kp)^T, phần tử BITS bit gói vào từ 32 bit; mỗi hàng là bội của 16 từ.
// Khối 32*WR*WC luồng tính ô BM x BN (BM = WR*MI*16, BN = WC*NJ*8); mỗi warp tính MI x NJ mảnh 16 x 8.
// Nạp trước hai tầng: trong khi nhân 16 từ K này, cp.async đã chép 16 từ K kế tiếp vào nửa kia vùng nhớ chung.
// Bố cục mảnh của m16n8k64 s4 trùng m16n8k32 s8 khi tính theo từ, nên cùng một cách lấy chỉ số.
// Độ dài lenA, lenB tính bằng byte; sai thì ghi mã lỗi 1, không đọc/ghi.
template <int BITS, int MI, int NJ, int WR, int WC>
__device__ void mm(const unsigned* A, const unsigned* B, const Out& o, bool fits, unsigned Mp, unsigned Np,
                   unsigned Kp, unsigned long long lenA, unsigned long long lenB) {
  const unsigned BM = WR * MI * 16, BN = WC * NJ * 8, T = 32 * WR * WC;
  unsigned long long rowBytes = (unsigned long long)Kp * BITS / 8;
  if (!fits || (unsigned long long)Mp * rowBytes > lenA || (unsigned long long)Np * rowBytes > lenB ||
      o.M > Mp || o.N > Np || Mp % BM || Np % BN || (rowBytes & 63)) {
    atomicExch(o.status, 1);
    return;
  }
  __shared__ __align__(16) unsigned sA[2][BM * P], sB[2][BN * P];
  unsigned W = (unsigned)(rowBytes >> 2), tilesN = Np / BN;
  unsigned bn = blockIdx.x % tilesN, bm = blockIdx.x / tilesN;
  if (bm >= Mp / BM) return;
  unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2, tig = lane & 3;
  unsigned wm = warp / WC, wn = warp % WC;
  const unsigned* gA = A + (unsigned long long)bm * BM * W;
  const unsigned* gB = B + (unsigned long long)bn * BN * W;
  int c[MI][NJ][4] = {};
  auto load = [&](int s, unsigned kw) {
    for (unsigned q = t; q < BM * 4; q += T)
      cp16(&sA[s][(q >> 2) * P + (q & 3) * 4], gA + (unsigned long long)(q >> 2) * W + kw + (q & 3) * 4);
    for (unsigned q = t; q < BN * 4; q += T)
      cp16(&sB[s][(q >> 2) * P + (q & 3) * 4], gB + (unsigned long long)(q >> 2) * W + kw + (q & 3) * 4);
    cp_commit();
  };
  unsigned steps = W / 16;
  load(0, 0);
  for (unsigned it = 0; it < steps; ++it) {
    cp_wait();
    __syncthreads();   // tầng `it` đã về đủ, và mọi warp đã nhân xong tầng trước (sắp bị ghi đè)
    if (it + 1 < steps) load((it + 1) & 1, (it + 1) * 16);
    const unsigned* a_ = sA[it & 1];
    const unsigned* b_ = sB[it & 1];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      unsigned a[MI][4], b[NJ][2];
      #pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        unsigned r0 = (wm * MI * 16 + mi * 16 + g) * P + ks * 8 + tig;
        a[mi][0] = a_[r0]; a[mi][1] = a_[r0 + 8 * P]; a[mi][2] = a_[r0 + 4]; a[mi][3] = a_[r0 + 8 * P + 4];
      }
      #pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        unsigned r0 = (wn * NJ * 8 + nj * 8 + g) * P + ks * 8 + tig;
        b[nj][0] = b_[r0]; b[nj][1] = b_[r0 + 4];
      }
      #pragma unroll
      for (int mi = 0; mi < MI; ++mi) _Pragma("unroll") for (int nj = 0; nj < NJ; ++nj) {
        if (BITS == 8)
          asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+r"(c[mi][nj][0]), "+r"(c[mi][nj][1]), "+r"(c[mi][nj][2]), "+r"(c[mi][nj][3])
                       : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[nj][0]), "r"(b[nj][1]));
        else
          asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
                       "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+r"(c[mi][nj][0]), "+r"(c[mi][nj][1]), "+r"(c[mi][nj][2]), "+r"(c[mi][nj][3])
                       : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]), "r"(b[nj][0]), "r"(b[nj][1]));
      }
    }
  }
  #pragma unroll
  for (int mi = 0; mi < MI; ++mi) _Pragma("unroll") for (int nj = 0; nj < NJ; ++nj) {
    unsigned row = bm * BM + wm * MI * 16 + mi * 16 + g, col = bn * BN + wn * NJ * 8 + nj * 8 + tig * 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      put(o, row + h * 8, col, c[mi][nj][h * 2]);
      put(o, row + h * 8, col + 1, c[mi][nj][h * 2 + 1]);
    }
  }
}

#define MM_ENTRY(name, bits, mi, nj, wr, wc) \
  extern "C" __global__ void __launch_bounds__(32 * wr * wc) name(const unsigned* A, const unsigned* B, OUT_ARGS) { \
    OUT_MAKE mm<bits, mi, nj, wr, wc>(A, B, o, fits, Mp, Np, Kp, lenA, lenB); \
  }
MM_ENTRY(i8mm, 8, 4, 4, 2, 4)
MM_ENTRY(i4mm, 4, 4, 4, 2, 4)
MM_ENTRY(i8mm64, 8, 2, 4, 2, 4)
MM_ENTRY(i4mm64, 4, 2, 4, 2, 4)

// Phép kiểm Freivalds: out[r*2+j] = tổng theo c của X[r][c] * v[c*2+j], cuốn vòng 2^64; một warp mỗi hàng.
// Độ dài tính bằng phần tử; sai thì ghi mã lỗi 1.
template <typename T>
__device__ void rowdot(const T* X, unsigned rows, unsigned cols, const unsigned long long* v, unsigned long long* out,
                       unsigned long long lenX, unsigned long long lenV, unsigned long long lenOut, int* status) {
  if ((unsigned long long)rows * cols > lenX || 2ull * cols > lenV || 2ull * rows > lenOut) {
    atomicExch(status, 1);
    return;
  }
  unsigned long long r = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  unsigned lane = threadIdx.x & 31;
  if (r >= rows) return;
  const T* x = X + r * cols;
  unsigned long long s0 = 0, s1 = 0;
  for (unsigned c = lane; c < cols; c += 32) {
    unsigned long long xv = (unsigned long long)(long long)x[c];
    s0 += xv * v[2ull * c];
    s1 += xv * v[2ull * c + 1];
  }
  for (int d = 16; d; d >>= 1) {
    s0 += __shfl_down_sync(0xffffffffu, s0, d);
    s1 += __shfl_down_sync(0xffffffffu, s1, d);
  }
  if (lane == 0) { out[2 * r] = s0; out[2 * r + 1] = s1; }
}

#define DOT_ENTRY(name, T) \
  extern "C" __global__ void name(const T* X, unsigned rows, unsigned cols, const unsigned long long* v, \
                                  unsigned long long* out, unsigned long long lenX, unsigned long long lenV, \
                                  unsigned long long lenOut, int* status) { \
    rowdot<T>(X, rows, cols, v, out, lenX, lenV, lenOut, status); \
  }
DOT_ENTRY(dot8, signed char)
DOT_ENTRY(dot32, int)
"""

# Nhân 2:4 (mma.sp) cần NVRTC đọc được PTX 8.5 (CUDA 12.5 trở lên) nên dịch riêng: trình dịch cũ vẫn
# dịch được các nhân ở trên.
_SPARSE_SOURCE = _COMMON + r"""
#define PW 20   // từ mỗi hàng trọng số nén trong vùng nhớ chung (một khối 128 cột gốc)
#define PX 36   // từ mỗi hàng A trong vùng nhớ chung (32 từ = 128 byte, thêm 4)

// Trọng số 2:4: mỗi nhóm 4 số liền nhau theo K có nhiều nhất 2 số khác 0. Ws có Np hàng (cột n của C),
// mỗi 128 cột gốc nén thành 20 từ: 16 từ giá trị (nhóm j ở byte 2j, 2j+1, số có chỉ số nhỏ trước) rồi 4 từ
// chỉ số (từ h, 4 bit thứ j cho nhóm 8h+j: hai chỉ số 2 bit, chỉ số nhỏ ở 2 bit thấp).
// Tensor core bỏ qua số 0 chỉ ở toán hạng bên trái, nên tính ô chuyển vị Ct = Ws * A^T: hàng là n, cột là m.
// Khối 32*WR*WC luồng tính ô BN x BM (BN = WR*MI*16 theo n, BM = WC*NJ*8 theo m), nạp trước hai tầng.
template <int MI, int NJ, int WR, int WC>
__device__ void sp(const unsigned* Ws, const unsigned* X, const Out& o, bool fits, unsigned Mp, unsigned Np,
                   unsigned Kp, unsigned long long lenW, unsigned long long lenX) {
  const unsigned BN = WR * MI * 16, BM = WC * NJ * 8, T = 32 * WR * WC;
  unsigned long long blocks = Kp / 128;
  if (!fits || (Kp & 127) || (unsigned long long)Np * blocks * 80 > lenW || (unsigned long long)Mp * Kp > lenX ||
      o.M > Mp || o.N > Np || Mp % BM || Np % BN) {
    atomicExch(o.status, 1);
    return;
  }
  __shared__ __align__(16) unsigned sW[2][BN * PW], sX[2][BM * PX];
  unsigned WW = (unsigned)(blocks * 20), XW = Kp / 4, tilesM = Mp / BM;
  unsigned bm = blockIdx.x % tilesM, bn = blockIdx.x / tilesM;
  if (bn >= Np / BN) return;
  unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2, tig = lane & 3;
  unsigned wn = warp / WC, wm = warp % WC;
  const unsigned* gW = Ws + (unsigned long long)bn * BN * WW;
  const unsigned* gX = X + (unsigned long long)bm * BM * XW;
  int c[MI][NJ][4] = {};
  auto load = [&](int s, unsigned it) {
    for (unsigned q = t; q < BN * 5; q += T)
      cp16(&sW[s][(q / 5) * PW + (q % 5) * 4], gW + (unsigned long long)(q / 5) * WW + it * 20 + (q % 5) * 4);
    for (unsigned q = t; q < BM * 8; q += T)
      cp16(&sX[s][(q >> 3) * PX + (q & 7) * 4], gX + (unsigned long long)(q >> 3) * XW + it * 32 + (q & 7) * 4);
    cp_commit();
  };
  unsigned steps = (unsigned)blocks;
  load(0, 0);
  for (unsigned it = 0; it < steps; ++it) {
    cp_wait();
    __syncthreads();   // tầng `it` đã về đủ, và mọi warp đã nhân xong tầng trước (sắp bị ghi đè)
    if (it + 1 < steps) load((it + 1) & 1, it + 1);
    const unsigned* w_ = sW[it & 1];
    const unsigned* x_ = sX[it & 1];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      unsigned a[MI][4], e[MI], b[NJ][4];
      #pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        unsigned r0 = (wn * MI * 16 + mi * 16 + g) * PW + ks * 8 + tig;
        a[mi][0] = w_[r0]; a[mi][1] = w_[r0 + 8 * PW]; a[mi][2] = w_[r0 + 4]; a[mi][3] = w_[r0 + 8 * PW + 4];
        e[mi] = w_[(wn * MI * 16 + mi * 16 + g + (tig & 1) * 8) * PW + 16 + ks * 2 + (tig >> 1)];
      }
      #pragma unroll
      for (int nj = 0; nj < NJ; ++nj) {
        unsigned r0 = (wm * NJ * 8 + nj * 8 + g) * PX + ks * 16 + tig;
        b[nj][0] = x_[r0]; b[nj][1] = x_[r0 + 4]; b[nj][2] = x_[r0 + 8]; b[nj][3] = x_[r0 + 12];
      }
      #pragma unroll
      for (int mi = 0; mi < MI; ++mi) _Pragma("unroll") for (int nj = 0; nj < NJ; ++nj)
        asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%0,%1,%2,%3}, %12, 0x0;"
                     : "+r"(c[mi][nj][0]), "+r"(c[mi][nj][1]), "+r"(c[mi][nj][2]), "+r"(c[mi][nj][3])
                     : "r"(a[mi][0]), "r"(a[mi][1]), "r"(a[mi][2]), "r"(a[mi][3]),
                       "r"(b[nj][0]), "r"(b[nj][1]), "r"(b[nj][2]), "r"(b[nj][3]), "r"(e[mi]));
    }
  }
  #pragma unroll
  for (int mi = 0; mi < MI; ++mi) _Pragma("unroll") for (int nj = 0; nj < NJ; ++nj) {
    unsigned n = bn * BN + wn * MI * 16 + mi * 16 + g, m = bm * BM + wm * NJ * 8 + nj * 8 + tig * 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      put(o, m, n + h * 8, c[mi][nj][h * 2]);
      put(o, m + 1, n + h * 8, c[mi][nj][h * 2 + 1]);
    }
  }
}

#define SP_ENTRY(name, mi, nj, wr, wc) \
  extern "C" __global__ void __launch_bounds__(32 * wr * wc) name(const unsigned* A, const unsigned* B, OUT_ARGS) { \
    OUT_MAKE sp<mi, nj, wr, wc>(B, A, o, fits, Mp, Np, Kp, lenB, lenA); \
  }
SP_ENTRY(s8mm, 4, 4, 2, 2)
"""

_cards = {}
_lock = threading.Lock()


def reference(a, b):
    """Bản đối chiếu độc lập: NumPy, cộng int32 cuốn vòng."""
    a, b = _check(a, b)
    return a.astype(np.int32) @ b.astype(np.int32)


def _matrix(x, name):
    x = np.asarray(x)
    if x.dtype != np.int8:
        raise TypeError(f"{name} nhận mảng int8")
    if x.ndim != 2:
        raise ValueError(f"{name} nhận ma trận hai chiều, không phải hình {x.shape}")
    return x


def _check(a, b, name="matmul_int8"):
    a, b = _matrix(a, name), _matrix(b, name)
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"hình không khớp: {a.shape} và {b.shape}")
    return a, b


def _check_int4(*arrays):
    """Số 4 bit có dấu: mọi giá trị phải trong [-8, 7]."""
    for x in arrays:
        if x.size and (int(x.min()) < -8 or int(x.max()) > 7):
            raise ValueError("matmul_int4 nhận giá trị trong [-8, 7]")


# ---------- lượng tử lại: int32 -> int8 ----------

def _ints(x, name, lo, hi):
    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.integer):
        raise TypeError(f"Requant: {name} nhận số nguyên hay mảng số nguyên")
    if x.ndim > 1:
        raise ValueError(f"Requant: {name} là một số hay mảng một chiều dài N")
    if x.size and (int(x.min()) < lo or int(x.max()) > hi):
        raise ValueError(f"Requant: {name} phải trong [{lo}, {hi}]")
    x = x.astype(np.int64)
    x.setflags(write=False)
    return x


_I32 = (-(1 << 31), (1 << 31) - 1)
_LIMITS = {"mult": _I32, "bias": _I32, "shift": (0, 62)}


class Requant:
    """Đổi kết quả int32 về int8 ngay trên card (chép về chỉ 1/4 số byte), theo từng cột n:

        s = c + bias               (cộng int32, tràn thì cuốn vòng như NumPy)
        y = kẹp((s * mult + 2^(shift-1)) >> shift, lo, hi)     (tính bằng int64, làm tròn nửa lên)

    mult, bias: số int32; shift trong [0, 62]; mỗi cái là một số (chung mọi cột) hay mảng dài N.
    lo, hi trong [-128, 127]; lo=0 là cắt số âm (relu). Mọi đường cho cùng từng giá trị với `apply`.
    mult, shift, bias được kiểm và chép thành mảng chỉ đọc (cả khi gán lại sau), nên bảng dựng một lần là đủ."""

    def __init__(self, mult, shift, bias=0, lo=-128, hi=127):
        self.mult, self.shift, self.bias = mult, shift, bias
        lo, hi = _ints(lo, "lo", -128, 127), _ints(hi, "hi", -128, 127)
        if lo.ndim or hi.ndim or lo > hi:
            raise ValueError("Requant: lo, hi là hai số với lo <= hi")
        self.lo, self.hi = int(lo), int(hi)

    def __setattr__(self, name, value):
        if name in _LIMITS:
            value = _ints(value, name, *_LIMITS[name])
            object.__setattr__(self, "_table", None)
        object.__setattr__(self, name, value)

    def table(self, n):
        """Bảng (n, 3) int32 chỉ đọc: bias, mult, shift của từng cột, như nhân trên card đọc. Dựng lại chỉ khi
        n hay tham số đổi (ở M nhỏ, dựng bảng mỗi lần tốn ~0,03 ms, ngang phần chép về tiết kiệm được)."""
        if self._table is not None and self._table.shape[0] == n:
            return self._table
        cols = []
        for name in ("bias", "mult", "shift"):
            x = getattr(self, name)
            if x.ndim and x.shape[0] != n:
                raise ValueError(f"Requant: {name} dài {x.shape[0]}, ma trận có {n} cột")
            cols.append(np.broadcast_to(x, (n,)))
        t = np.stack(cols, 1).astype(np.int32)
        t.setflags(write=False)
        self._table = t
        return t

    def apply(self, c):
        """Bản đối chiếu NumPy: c (M, N) int32 -> (M, N) int8."""
        q = self.table(c.shape[1]).astype(np.int64)
        s = (c.astype(np.int64) + q[:, 0]).astype(np.int32).astype(np.int64)
        shift = q[:, 2]
        p = s * q[:, 1] + np.where(shift > 0, np.left_shift(1, np.maximum(shift - 1, 0)), 0)
        return np.clip(np.right_shift(p, shift), self.lo, self.hi).astype(np.int8)


def _requant(requant):
    if requant is not None and not isinstance(requant, Requant):
        raise TypeError("requant nhận một Requant hay None")


# ---------- kiểm nhanh kết quả (Freivalds) ----------

class ResultMismatch(RuntimeError):
    """Phép kiểm Freivalds thấy kết quả nhân không khớp đầu vào (lỗi phần cứng hay lỗi nhân)."""


def _verify_limit(bits):
    """K lớn nhất mà a @ b không thể tràn int32 (|tích| <= 128*128 với int8, 8*8 với int4). Phép kiểm cần
    điều này: khi không tràn, c đúng bằng tích nguyên nên mọi sai khác đều nhỏ hơn 2^32."""
    return ((1 << 31) - 1) // (16384 if bits == 8 else 64)


def _vectors(n):
    """Hai vectơ ngẫu nhiên (n, 2) uint64."""
    return np.random.default_rng().integers(0, np.iinfo(np.uint64).max, (n, 2), dtype=np.uint64, endpoint=True)


def _same(a, u, c, r):
    """a (B r) == c r, mọi phép cuốn vòng 2^64 (số âm mở rộng dấu)."""
    return np.array_equal(a.astype(np.uint64) @ u, c.astype(np.uint64) @ r)


def freivalds(a, b, c, r=None):
    """Kiểm c == a @ b (a, b int8; c int32) trong O(MK + KN + MN) thay vì O(MKN): so a (B r) với c r cho hai
    vectơ ngẫu nhiên r, tính cuốn vòng 2^64. K không vượt ngưỡng không tràn (131071 với int8) thì mọi sai khác
    e của c đều 0 < |e| < 2^32, nên mỗi vectơ bỏ sót với xác suất <= 2^-33; hai vectơ: <= 2^-66.
    `r` (N, 2) uint64 để lặp lại một lần kiểm; mặc định rút ngẫu nhiên."""
    a, b = _check(a, b, "freivalds")
    c = np.asarray(c)
    if c.dtype != np.int32 or c.shape != (a.shape[0], b.shape[1]):
        raise ValueError(f"c phải là int32 hình {(a.shape[0], b.shape[1])}")
    if a.shape[1] > _verify_limit(8):
        raise ValueError(f"freivalds cần K <= {_verify_limit(8)} (không tràn int32)")
    r = _vectors(b.shape[1]) if r is None else r
    return _same(a, b.astype(np.uint64) @ r, c, r)


def _verify(verify, k, bits):
    if verify and k > _verify_limit(bits):
        raise ValueError(f"verify cần K <= {_verify_limit(bits)} để tích không tràn int32, K là {k}")


def _finish(c, requant, check=None):
    """Kiểm (nếu có `check` = (a, u, r)) rồi lượng tử lại (nếu có) kết quả int32 tính trên máy chủ/Vulkan."""
    if check is not None and not _same(check[0], check[1], c, check[2]):
        raise ResultMismatch("kết quả nhân không khớp phép kiểm Freivalds")
    return c if requant is None else requant.apply(c)


# ---------- trọng số thưa 2:4 ----------

def _groups(b):
    """b (K, N) đệm 0 cho K lên bội 4 -> (K/4, 4, N): các nhóm 4 số liền nhau theo K."""
    k, n = b.shape
    x = np.zeros((-(-k // 4) * 4, n), np.int8)
    x[:k] = b
    return x.reshape(-1, 4, n)


def is_2_4(b):
    """Mỗi nhóm 4 số liền nhau theo K (cột của b) có nhiều nhất 2 số khác 0."""
    return bool(((_groups(_matrix(b, "is_2_4")) != 0).sum(1) <= 2).all())


def prune_2_4(b):
    """Giữ 2 số lớn nhất (theo trị tuyệt đối; bằng nhau thì số đứng trước) trong mỗi nhóm 4 số liền nhau theo
    K, còn lại thành 0: trọng số theo mẫu 2:4 cho Weights(..., sparse=True). Kết quả nhân đổi (đây là cắt tỉa
    mô hình), nhưng nhân với trọng số đã cắt thì mọi đường vẫn cho cùng từng giá trị."""
    b = _matrix(b, "prune_2_4")
    g = _groups(b)
    order = np.argsort(-np.abs(g.astype(np.int16)), axis=1, kind="stable")
    keep = np.zeros(g.shape, bool)
    np.put_along_axis(keep, order[:, :2], True, 1)
    return (g * keep).reshape(-1, b.shape[1])[:b.shape[0]]


def _compress_2_4(b, np_, kp):
    """b (K, N) đã theo mẫu 2:4 -> trọng số nén cho nhân s8mm (bố cục: xem _SPARSE_SOURCE): mỗi hàng n,
    mỗi 128 số theo K thành 64 byte giá trị rồi 16 byte chỉ số."""
    k, n = b.shape
    bt = np.zeros((np_, kp), np.int8)
    bt[:n, :k] = b.T
    g = bt.reshape(np_, kp // 4, 4)
    idx = np.sort(np.argsort(g == 0, axis=-1, kind="stable")[..., :2], axis=-1)
    vals = np.take_along_axis(g, idx, -1).reshape(np_, kp // 128, 64)
    nib = (idx[..., 0] | (idx[..., 1] << 2)).astype(np.uint32).reshape(np_, kp // 128, 4, 8)
    meta = (nib << (4 * np.arange(8, dtype=np.uint32))).sum(-1, dtype=np.uint32)
    return np.concatenate([vals.view(np.uint8), meta.view(np.uint8)], -1).reshape(-1)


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


def matmul_int8(a, b, gpu=None, backend="auto", requant=None, verify=False):
    """a (M, K) int8 @ b (K, N) int8 -> (M, N) int32, mọi đường cho cùng từng giá trị.

    backend "auto": tensor core nếu có card CUDA sm_80+ (`gpu`: một synbit.cuda.Gpu, không đưa thì tự mở
    card đầu tiên); không thì ma trận hợp tác của Vulkan (cùng phần cứng, mọi hãng có
    VK_KHR_cooperative_matrix); không thì chương trình SynBit dùng dot4 trên đường tốt nhất có (card
    Vulkan/CUDA, hay CPU); không chạy được nữa thì NumPy. "tensor", "coop", "cpu", "vulkan", "gpu" ép một
    đường (lỗi nếu không có); "numpy" là bản đối chiếu.

    requant: một Requant thì trả (M, N) int8 đã lượng tử lại (trên card với tensor core).
    verify=True: kiểm tích int32 bằng Freivalds (trên card với tensor core; cần K <= 131071), sai thì
    ResultMismatch. Phép kiểm xem tích int32, không xem bước lượng tử lại."""
    a, b = _check(a, b)
    return _dispatch(a, b, gpu, backend, 8, requant, verify)


def matmul_int4(a, b, gpu=None, backend="auto", requant=None, verify=False):
    """Như matmul_int8 nhưng mỗi giá trị là số 4 bit có dấu (mảng int8, giá trị trong [-8, 7]).

    Tensor core nhân 4 bit nhanh gấp đôi 8 bit và dữ liệu gửi lên card nhỏ một nửa. Kết quả vẫn là số
    nguyên chính xác, cùng từng giá trị với NumPy. Không có tensor core thì dùng đúng các đường của int8
    (giá trị 4 bit cũng là giá trị int8 hợp lệ), nên ra cùng kết quả."""
    a, b = _check(a, b, "matmul_int4")
    return _dispatch(a, b, gpu, backend, 4, requant, verify)


def _dispatch(a, b, gpu, backend, bits, requant, verify):
    _requant(requant)
    _verify(verify, a.shape[1], bits)
    if backend in ("auto", "tensor"):
        try:
            return _tensor(a, b, gpu, bits, requant, verify)
        except _NoTensorCore:
            if backend == "tensor":
                raise
    if bits == 4:
        _check_int4(a, b)
    check = None
    if verify:
        r = _vectors(b.shape[1])
        check = (a, b.astype(np.uint64) @ r, r)
    return _finish(_int32(a, b, backend), requant, check)


def _int32(a, b, backend):
    """Tích int32 trên các đường không phải tensor core."""
    if backend == "numpy":
        return reference(a, b)
    if backend == "coop":
        return _coop(a, b)
    if backend != "auto":
        return portable(a, b, backend)
    try:
        return _coop(a, b)
    except _NoCoop:
        pass
    try:
        return portable(a, b, "auto")
    except Exception:
        return reference(a, b)


class _NoTensorCore(RuntimeError):
    pass


class _NoCoop(RuntimeError):
    """Máy này không chạy được đường ma trận hợp tác Vulkan (không card/thiếu tính năng/quá lớn)."""


# ---------- tensor core (CUDA) ----------

def _padded(n, k, bits, sparse=False):
    """Cỡ đã đệm của B: (N lên bội 128, K, số byte mỗi hàng B). Dày: K sao cho mỗi hàng là bội 64 byte.
    2:4: K lên bội 128, mỗi 128 số nén thành 80 byte. Mỗi hàng A (đệm M theo cỡ ô) có K * bits / 8 byte."""
    np_ = -(-n // 128) * 128
    if sparse:
        kp = -(-k // 128) * 128
        return np_, kp, kp // 128 * 80
    kp = -(-k // (512 // bits)) * (512 // bits)
    return np_, kp, kp * bits // 8


def _fits(m, n, kp, bits, brow):
    """Mọi vùng nhớ dưới MAX_BYTES (M đệm theo ô lớn nhất, 128)."""
    return max(-(-m // 128) * 128 * kp * bits // 8, -(-n // 128) * 128 * brow, m * n * 4) < MAX_BYTES


class _Prepared:
    """B đã đệm, chuyển vị (hay nén 2:4) trong `buf` trên card."""

    def __init__(self, buf, n, k, bits, sparse):
        self.buf, self.n, self.bits, self.sparse = buf, n, bits, sparse
        self.np_, self.kp, _ = _padded(n, k, bits, sparse)


class _Card:
    """Nhân đã dịch và vùng nhớ dùng lại giữa các lần gọi cho một card CUDA. Vùng nhớ chỉ lớn lên khi cần
    (không cấp/giải phóng mỗi lần gọi); `release_buffers()` trả lại. Mọi lần gọi trên card đi qua `lock`."""

    def __init__(self, gpu):
        self.gpu, self.lock = gpu, threading.Lock()
        self._fns, self._bufs, self._waves = {}, {}, {}
        self._table = None   # bảng Requant đang nằm trong vùng "q"

    def fn(self, name):
        if name not in self._fns:
            self._fns[name] = self.gpu.compile(_SPARSE_SOURCE if name == "s8mm" else _SOURCE, name)
        return self._fns[name]

    def wave(self, name, block):
        """Số khối của nhân `name` chạy cùng lúc trên cả card (số khối mỗi SM x số SM), hỏi driver."""
        if name not in self._waves:
            cu, ck = self.gpu.cu, self.gpu._ck
            per, dev, sms = C.c_int(), C.c_int(), C.c_int()
            ck(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(C.byref(per), self.fn(name), block, C.c_size_t(0)))
            ck(cu.cuCtxGetDevice(C.byref(dev)))
            ck(cu.cuDeviceGetAttribute(C.byref(sms), 16, dev))   # 16: số SM
            self._waves[name] = per.value * sms.value
        return self._waves[name]

    def tile(self, m, w):
        """(nhân, số hàng M mỗi ô, số luồng mỗi khối) cho A có m hàng nhân với `w`. 2:4: luôn s8mm (ô 64 x 128).
        Dày: ô 128 x 128 nếu số ô lấp đầy card ít nhất một lượt; không thì ô 64 x 128 cho gấp đôi số khối
        (ở M nhỏ, ô lớn để nhiều SM ngồi không). Đo ở RTX 4070: results/int8_matmul.md."""
        if w.sparse:
            return "s8mm", 64, 128
        name = "i8mm" if w.bits == 8 else "i4mm"
        if -(-m // 128) * (w.np_ // 128) >= self.wave(name, 256):
            return name, 128, 256
        return name + "64", 64, 256

    def buf(self, name, nbytes):
        b = self._bufs.get(name)
        if b is None or b.nbytes < nbytes:
            if b is not None:
                b.free()
            b = self._bufs[name] = self.gpu.alloc(nbytes)
        return b

    def release(self):
        for b in self._bufs.values():
            b.free()
        self._bufs.clear()
        self._table = None

    def table(self, requant, n):
        """Vùng "q" chứa bảng của `requant` cho n cột; chỉ gửi lên khi bảng khác lần trước (ở M nhỏ, gửi
        48 KB mỗi lần tốn hơn phần chép về tiết kiệm được)."""
        t = requant.table(n)
        if self._table is not t and (self._table is None or not np.array_equal(self._table, t)):
            self._table = None
            self.buf("q", t.nbytes).upload(t)
            self._table = t
        return self._bufs["q"]

    def prep(self, host, dst, rows_p, kp, transpose, bits, status):
        """Gửi `host` (int8) lên rồi đệm 0 (và chuyển vị) vào `dst` ngay trên card, gói 4 bit nếu bits=4.
        Chuyển vị trên card vì NumPy chuyển vị mảng int8 chậm (~110 ms ở 4096 x 4096)."""
        u32, u64 = C.c_uint32, C.c_uint64
        raw = self.buf("raw", host.nbytes)
        raw.upload(np.ascontiguousarray(host))
        sr, sc = host.shape
        count = rows_p * kp * bits // 8
        self.gpu.launch(self.fn("i8prep" if bits == 8 else "i4prep"), count,
                        [raw, dst, u32(sr), u32(sc), u32(rows_p), u32(kp), C.c_int(int(transpose)),
                         u64(host.size), u64(count), status])

    def rowdot(self, name, x, rows, cols, v, out, status):
        """out (rows, 2) = x (rows, cols) * v (cols, 2), cuốn vòng 2^64; `name` dot8 (x int8) hay dot32 (int32)."""
        u32, u64 = C.c_uint32, C.c_uint64
        size = 1 if name == "dot8" else 4
        self.gpu.launch(self.fn(name), rows * 32, [x, u32(rows), u32(cols), v, out, u64(x.nbytes // size),
                                                   u64(v.nbytes // 8), u64(out.nbytes // 8), status])

    def vectors(self, k, n, dr, du, status):
        """Rút hai vectơ ngẫu nhiên r (n, 2) vào `dr` và tính u = B r vào `du`, với B (k, n) đang ở vùng "raw"."""
        dr.upload(_vectors(n))
        self.rowdot("dot8", self.buf("raw", 0), k, n, dr, du, status)

    def mm(self, tile, da, w, m, dc, dy, dq, requant, ds):
        """Chỉ chạy nhân `tile` (từ tile()) trên A đã đệm trong `da`: ghi int32 vào `dc` và/hoặc int8 lượng tử
        lại vào `dy` (bảng `dq`); vùng nào None thì bỏ. Cỡ thật mỗi vùng đưa vào để nhân tự kiểm biên."""
        name, bm, block = tile
        mp = -(-m // bm) * bm
        null, i32, u32, u64 = C.c_uint64(0), C.c_int, C.c_uint32, C.c_uint64
        lo, hi = (requant.lo, requant.hi) if requant else (0, 0)
        self.gpu.launch(self.fn(name), (mp // bm) * (w.np_ // 128) * block,
                        [da, w.buf, dc or null, dy or null, dq or null, i32(lo), i32(hi), u32(m), u32(w.n),
                         u32(mp), u32(w.np_), u32(w.kp), u64(da.nbytes), u64(w.buf.nbytes),
                         u64(dc.nbytes // 4 if dc else 0), u64(dy.nbytes if dy else 0),
                         u64(dq.nbytes // 4 if dq else 0), ds], block=block)

    def run(self, a, w, requant=None, check=None):
        """a * B với B đã chuẩn bị trong `w` (_Prepared); gọi khi đang giữ `lock`, mã lỗi đã xoá về 0.
        requant: trả int8 lượng tử lại ngay trên card (chỉ chép về int8). check: (r, u = B r) trên card thì
        kiểm Freivalds a u == C r cũng trên card (chỉ chép về 2 x 2M số), sai thì ResultMismatch."""
        from .cuda import CudaError
        m, k = a.shape
        n = w.n
        tile = self.tile(m, w)
        mp = -(-m // tile[1]) * tile[1]
        da, ds = self.buf("a", mp * w.kp * w.bits // 8), self.buf("status", 4)
        self.prep(a, da, mp, w.kp, False, w.bits, ds)
        if check:
            dv = self.buf("v", 16 * m)
            self.rowdot("dot8", self.buf("raw", 0), m, k, check[1], dv, ds)
        dc = self.buf("c", m * n * 4) if requant is None or check else None
        dy = self.buf("y", m * n) if requant else None
        dq = self.table(requant, n) if requant else None
        self.mm(tile, da, w, m, dc, dy, dq, requant, ds)
        if check:
            dw = self.buf("w", 16 * m)
            self.rowdot("dot32", dc, m, n, check[0], dw, ds)
        self.gpu.sync()
        _status(ds, CudaError)
        if check and not np.array_equal(dv.download(2 * m, np.uint64), dw.download(2 * m, np.uint64)):
            raise ResultMismatch("kết quả nhân trên card không khớp phép kiểm Freivalds")
        # Mảng tải về đã thuộc người gọi (vùng nhớ ghim được trả lại kho khi mảng bị bỏ), không cần chép
        # thêm: chép 64 MB vào bộ nhớ mới ở 4096² tốn ~15 ms, gần bằng mọi bước khác cộng lại.
        if requant:
            return dy.download(m * n, np.int8).reshape(m, n)
        return dc.download(m * n, np.int32).reshape(m, n)


def _status(ds, error):
    code = int(ds.download(1, np.int32)[0])
    if code == 2:
        raise ValueError("matmul_int4 nhận giá trị trong [-8, 7]")
    if code:
        raise error("nhân số nguyên từ chối kích thước vùng nhớ")


def _card(gpu):
    """Card CUDA có tensor core cho `gpu` (None: card đầu tiên), hay _NoTensorCore."""
    if gpu is None:
        gpu = _default_gpu()
    if gpu is None or not tensor_core_ready(gpu):
        raise _NoTensorCore("không có card CUDA sm_80 trở lên")
    with _lock:
        key = id(gpu)
        if key not in _cards or _cards[key].gpu is not gpu:
            _cards[key] = _Card(gpu)
        return _cards[key]


def _tensor(a, b, gpu, bits, requant=None, verify=False):
    m, k = a.shape
    n = b.shape[1]
    if m == 0 or n == 0 or k == 0:
        return _finish(np.zeros((m, n), np.int32), requant)
    np_, kp, row = _padded(n, k, bits)
    if not _fits(m, n, kp, bits, row):
        raise _NoTensorCore("ma trận quá lớn cho chỉ số 32 bit")
    card = _card(gpu)
    with card.lock:
        ds = card.buf("status", 4).zero()
        w = _Prepared(card.buf("b", np_ * row), n, k, bits, False)
        card.prep(b, w.buf, np_, kp, True, bits, ds)
        check = None
        if verify:   # u = B r ngay khi B còn ở vùng "raw"
            check = (card.buf("r", 16 * n), card.buf("u", 16 * k))
            card.vectors(k, n, *check, ds)
        return card.run(a, w, requant, check)


def release_buffers():
    """Trả lại vùng nhớ giữ giữa các lần gọi (CUDA và Vulkan). Trọng số giữ trên card (Weights) vẫn còn."""
    with _lock:
        cards = list(_cards.values())
    for card in cards:
        with card.lock:
            card.release()
    try:
        lib = _coop_lib()
    except _NoCoop:
        return
    for device in list(_coop_names):
        _call(lib, lib.synbit_coop_release(device))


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


# ---------- ma trận hợp tác (Vulkan) ----------

def _coop_lib():
    from . import rust_core
    try:
        lib = rust_core._load()
        lib.synbit_coop_weights_2_4   # lõi cũ chưa có đủ hàm thì coi như không hỗ trợ
    except (OSError, AttributeError) as e:   # chưa dựng lõi Rust, hay lõi cũ chưa có hàm này
        raise _NoCoop(f"lõi Rust không có đường ma trận hợp tác: {e}") from e
    if not getattr(lib, "_coop_typed", False):
        i32, size, ptr = C.c_int32, C.c_size_t, C.c_void_p
        for name, args in [
            ("synbit_coop_ready", [i32, C.POINTER(i32)]),
            ("synbit_coop_matmul_i8", [i32, ptr, ptr, size, size, size, ptr]),
            ("synbit_coop_weights", [i32, ptr, size, size, C.POINTER(C.c_uint64)]),
            ("synbit_coop_weights_2_4", [i32, ptr, size, size, C.POINTER(C.c_uint64)]),
            ("synbit_coop_matmul_weights", [i32, C.c_uint64, ptr, size, size, size, ptr]),
            ("synbit_coop_weights_free", [i32, C.c_uint64]),
            ("synbit_coop_set_tile", [i32, C.c_uint32, C.c_uint32]),
            ("synbit_coop_release", [i32]),
            ("synbit_coop_last_times", [i32, ptr]),
        ]:
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, ptr
        lib._coop_typed = True
    return lib


def _text(lib, ptr):
    try:
        return C.string_at(ptr).decode("utf8", "replace")
    finally:
        lib.synbit_free(ptr)


def _call(lib, err):
    """Lỗi từ lõi Rust (con trỏ chuỗi, null là xong) thành ngoại lệ."""
    if err:
        raise RuntimeError(f"ma trận hợp tác Vulkan: {_text(lib, err)}")


def coop_ready(device=-1):
    """Tên card chạy được ma trận hợp tác int8 của Vulkan (device -1: card đầu tiên dùng được), hay None."""
    try:
        lib = _coop_lib()
    except _NoCoop:
        return None
    ok = C.c_int32(0)
    text = _text(lib, lib.synbit_coop_ready(device, C.byref(ok)))
    return text if ok.value else None


TILES = [(tm, tn) for tm in (1, 2, 4) for tn in (1, 2, 4)]
_coop_tiles = {}        # device -> ô đang đặt trong lõi (lần nhân gần nhất)
_coop_names = {}        # device -> tên card
_coop_plan = {}         # tên card -> {lớp cỡ: ô}, đọc từ coop_tiles.json và bổ sung khi đo
_coop_lock = threading.RLock()   # đặt ô rồi nhân là một bước: luồng khác không chen giữa
TUNE_K = 1024           # K khi đo một lớp cỡ: ô tốt nhất không đổi theo K (đo K 1024 và 4096 cùng thứ hạng)


def shape_class(m, n):
    """Lớp cỡ của kết quả (M, N) cho việc chọn ô Vulkan: số khối 64 hàng và 64 cột làm tròn lên lũy thừa 2,
    tối đa 64 (từ 4096 trở lên chung một lớp). Trả về hình đại diện "MxN", ví dụ shape_class(16, 4000) =
    "64x4096". Ô tốt nhất đổi theo hình kết quả (M nhỏ hợp ô dẹt) chứ không theo K."""
    def edge(x):
        return 64 << min((-(-x // 64) - 1).bit_length(), 6)
    return f"{edge(m)}x{edge(n)}"


def _tile_file():
    from . import ispc_setup
    import os
    from pathlib import Path
    base = os.environ.get("SYNBIT_CACHE_DIR")
    return (Path(base) if base else ispc_setup.data_dir()) / "coop_tiles.json"


def coop_last_times(device=-1):
    """Thời gian (ms) của lần nhân Vulkan gần nhất: chuẩn bị trên máy chủ, gửi lên, nhân, chép về (đồng hồ
    card, NaN nếu card không có), đọc ra mảng và chờ card (đồng hồ máy chủ)."""
    lib = _coop_lib()
    out = (C.c_double * 6)()
    _call(lib, lib.synbit_coop_last_times(device, out))
    return dict(zip(("stage", "upload", "kernel", "download", "readout", "wait"), out))


def _plan(name):
    """Bảng ô đã đo của card `name` (đọc tệp một lần). Tệp kiểu cũ (một ô cho cả card) thì bỏ, đo lại."""
    import json
    if name not in _coop_plan:
        path = _tile_file()
        saved = json.loads(path.read_text("utf8")).get(name) if path.exists() else None
        _coop_plan[name] = dict(saved) if isinstance(saved, dict) else {}
    return _coop_plan[name]


def _set_tile(lib, device, tile):
    if _coop_tiles.get(device) != tile:
        _call(lib, lib.synbit_coop_set_tile(device, *tile))
        _coop_tiles[device] = tile


def tune_coop(device=-1, size=None, runs=3, save=True, m=1024, n=1024, k=TUNE_K):
    """Đo thời gian nhân (đồng hồ card) của mọi cỡ ô cho hình M×K×N (size: M = K = N) trên card này, chọn ô
    nhanh nhất cho lớp cỡ shape_class(m, n) và ghi nhớ theo tên card. Mọi ô phải cho cùng từng giá trị;
    khác thì báo lỗi. Trả về (ô, {ô: ms})."""
    import json
    import time
    if size is not None:
        m = n = k = size
    name = coop_ready(device)
    if name is None:
        raise _NoCoop("không có card Vulkan chạy ma trận hợp tác int8")
    lib = _coop_lib()
    rng = np.random.default_rng(2026)
    a, b = rng.integers(-128, 128, (m, k), dtype=np.int8), rng.integers(-128, 128, (k, n), dtype=np.int8)
    c = np.empty((m, n), np.int32)
    first, times = None, {tile: float("inf") for tile in TILES}
    with _coop_lock:
        # Đo xen kẽ theo vòng (mọi ô một lượt, lặp lại) sau một vòng nóng máy: card đang ở mức xung nhịp thấp
        # tăng tốc dần khi bận, đo lần lượt từng ô thì ô đo sau được lợi (đã thấy 1x1 2,8 ms thay vì 0,24 ms).
        for round_ in range(runs + 1):
            for tile in TILES:
                _set_tile(lib, device, tile)
                start = time.perf_counter()
                _call(lib, lib.synbit_coop_matmul_i8(device, a.ctypes.data, b.ctypes.data, m, n, k, c.ctypes.data))
                wall = (time.perf_counter() - start) * 1e3
                if first is None:
                    first = c.copy()
                elif not np.array_equal(first, c):
                    raise RuntimeError(f"ô {tile} cho kết quả khác ô {TILES[0]}: lõi Vulkan sai")
                if round_:
                    kernel = coop_last_times(device)["kernel"]
                    times[tile] = min(times[tile], wall if np.isnan(kernel) else kernel)
        tile = min(times, key=times.get)
        _set_tile(lib, device, tile)
        _plan(name)[shape_class(m, n)] = list(tile)
        if save:
            path = _tile_file()
            saved = json.loads(path.read_text("utf8")) if path.exists() else {}
            if not isinstance(saved.get(name), dict):
                saved[name] = {}
            saved[name][shape_class(m, n)] = list(tile)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(saved, ensure_ascii=False, indent=1), "utf8")
    return tile, times


def _use_coop(device):
    """Mở đường Vulkan trên `device` (lỗi _NoCoop nếu card không chạy được)."""
    lib = _coop_lib()
    if device not in _coop_names:
        ok = C.c_int32(0)
        name = _text(lib, lib.synbit_coop_ready(device, C.byref(ok)))
        if not ok.value:
            raise _NoCoop(name)
        _coop_names[device] = name
    return lib


def _coop_tile(lib, device, m, n):
    """Đặt ô cho kết quả M×N (gọi trong _coop_lock): SYNBIT_COOP_TILE (vd "4x4") nếu có; không thì ô đã đo
    cho lớp cỡ này trên tên card này; chưa có thì đo một lần lớp đó (hình đại diện, K = TUNE_K; vài chục đến
    vài trăm ms) rồi ghi nhớ."""
    import os
    fixed = os.environ.get("SYNBIT_COOP_TILE")
    if fixed:
        _set_tile(lib, device, tuple(int(x) for x in fixed.lower().split("x")))
        return
    plan = _plan(_coop_names[device])
    key = shape_class(m, n)
    if key in plan:
        _set_tile(lib, device, tuple(plan[key]))
    else:
        rm, rn = (int(x) for x in key.split("x"))
        tune_coop(device, runs=2, m=rm, n=rn)


def _coop_fits(m, n, k):
    mp, np_, kp = -(-m // 64) * 64, -(-n // 64) * 64, -(-k // 32) * 32
    return max(mp * kp, np_ * kp, mp * np_ * 4) < MAX_BYTES


def _coop(a, b, device=-1):
    """Ma trận hợp tác Vulkan (lõi Rust: `rust/src/coop.rs`). Chỉ lỗi "không hỗ trợ" mới thành _NoCoop;
    lỗi khi đã chạy được thì nêu ra, không âm thầm đổi đường."""
    m, k = a.shape
    n = b.shape[1]
    if m == 0 or n == 0 or k == 0:
        return np.zeros((m, n), np.int32)
    if not _coop_fits(m, n, k):
        raise _NoCoop("ma trận quá lớn cho chỉ số 32 bit")
    lib = _use_coop(device)
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    c = np.empty((m, n), np.int32)
    with _coop_lock:
        _coop_tile(lib, device, m, n)
        _call(lib, lib.synbit_coop_matmul_i8(device, a.ctypes.data, b.ctypes.data, m, n, k, c.ctypes.data))
    return c


# ---------- trọng số giữ trên card ----------

class Weights:
    """Ma trận bên phải (K, N) giữ sẵn trên card để nhân nhiều lần (ví dụ trọng số của một lớp mạng):
    mỗi lần `matmul(a)` chỉ gửi `a` lên và chép kết quả về, không gửi lại B.

        w = Weights(b)              # b: (K, N) int8; bits=4 nếu giá trị trong [-8, 7]
        c = w.matmul(a)             # = matmul_int8(a, b), cùng từng giá trị
        w.close()                   # hay dùng `with Weights(b) as w:`

    sparse=True: b theo mẫu 2:4 (is_2_4; cắt bằng prune_2_4), tensor core nén b một nửa và bỏ qua số 0
    (mma.sp); Vulkan không có lệnh nhân thưa nên giữ b nén trên card (5/8 cỡ) và tự bung trong nhân;
    kết quả vẫn đúng bằng a @ b. Chọn đường như matmul_int8 ("auto": tensor core, rồi Vulkan,
    rồi giữ B ở máy chủ cho các đường khác). Hai vectơ kiểm Freivalds và u = B r rút một lần lúc tạo."""

    def __init__(self, b, bits=8, gpu=None, backend="auto", device=-1, sparse=False):
        if bits not in (4, 8):
            raise ValueError("bits là 4 hoặc 8")
        b = _matrix(b, "Weights")
        if bits == 4:
            _check_int4(b)
        if sparse and bits != 8:
            raise ValueError("trọng số 2:4 chỉ có với int8")
        if sparse and not is_2_4(b):
            raise ValueError("b không theo mẫu 2:4 (mỗi 4 số liền nhau theo K có nhiều nhất 2 số khác 0); "
                             "cắt bằng prune_2_4(b)")
        self.k, self.n = b.shape
        self.bits, self.sparse, self.backend = bits, sparse, None
        self._card, self._w, self._bufs, self._check, self._id, self._host = None, None, [], None, None, None
        if self.k == 0 or self.n == 0:
            self.backend, self._host = "numpy", b
            return
        verify = self.k <= _verify_limit(bits)
        if backend in ("auto", "tensor"):
            try:
                self._to_tensor(b, gpu, verify)
                return
            except _NoTensorCore:
                if backend == "tensor":
                    raise
        if verify:
            r = _vectors(self.n)
            self._check = (b.astype(np.uint64) @ r, r)
        if backend in ("auto", "coop"):
            try:
                self._to_coop(b, device)
                return
            except _NoCoop:
                if backend == "coop":
                    raise
        self.backend, self._host = ("auto" if backend in ("auto", "tensor") else backend), b.copy()

    def _to_tensor(self, b, gpu, verify):
        from .cuda import CudaError
        np_, kp, row = _padded(self.n, self.k, self.bits, self.sparse)
        if not _fits(0, self.n, kp, self.bits, row):
            raise _NoTensorCore("ma trận quá lớn cho chỉ số 32 bit")
        card = _card(gpu)
        alloc = card.gpu.alloc
        try:
            with card.lock:
                ds = card.buf("status", 4).zero()
                self._bufs.append(alloc(np_ * row))
                if self.sparse:
                    self._bufs[0].upload(_compress_2_4(b, np_, kp))
                    if verify:
                        card.buf("raw", b.nbytes).upload(np.ascontiguousarray(b))
                else:
                    card.prep(b, self._bufs[0], np_, kp, True, self.bits, ds)
                if verify:   # u = B r ngay khi B còn ở vùng "raw"
                    self._bufs += [alloc(16 * self.n), alloc(16 * self.k)]
                    card.vectors(self.k, self.n, *self._bufs[1:], ds)
                card.gpu.sync()
                _status(ds, CudaError)
        except BaseException:
            self._free()
            raise
        self.backend, self._card = "tensor", card
        self._w = _Prepared(self._bufs[0], self.n, self.k, self.bits, self.sparse)
        self._check = tuple(self._bufs[1:]) or None

    def _to_coop(self, b, device):
        if not _coop_fits(1, self.n, self.k):
            raise _NoCoop("ma trận quá lớn cho chỉ số 32 bit")
        lib = _use_coop(device)
        b = np.ascontiguousarray(b)
        made = C.c_uint64(0)
        upload = lib.synbit_coop_weights_2_4 if self.sparse else lib.synbit_coop_weights
        _call(lib, upload(device, b.ctypes.data, self.k, self.n, C.byref(made)))
        self.backend, self._lib, self._device, self._id = "coop", lib, device, made.value

    def matmul(self, a, requant=None, verify=False):
        """a (M, K) int8 -> (M, N) int32 = a @ B; requant, verify như matmul_int8."""
        if self.backend is None:
            raise RuntimeError("Weights đã đóng")
        a = _matrix(a, "Weights.matmul")
        if a.shape[1] != self.k:
            raise ValueError(f"hình không khớp: {a.shape} và {(self.k, self.n)}")
        _requant(requant)
        _verify(verify, self.k, self.bits)
        m = a.shape[0]
        if self.bits == 4 and self.backend != "tensor":
            _check_int4(a)
        if m == 0 or self.k == 0 or self.n == 0:   # (Weights(backend="numpy") vẫn nhân thật ở dưới)
            return _finish(np.zeros((m, self.n), np.int32), requant)
        if self.backend == "tensor":
            if not _fits(m, self.n, self._w.kp, self.bits, 0):
                raise ValueError("ma trận trái quá lớn cho chỉ số 32 bit")
            with self._card.lock:
                self._card.buf("status", 4).zero()
                return self._card.run(a, self._w, requant, self._check if verify else None)
        if self.backend == "coop":
            if not _coop_fits(m, self.n, self.k):
                raise ValueError("ma trận trái quá lớn cho chỉ số 32 bit")
            a = np.ascontiguousarray(a)
            c = np.empty((m, self.n), np.int32)
            with _coop_lock:
                _coop_tile(self._lib, self._device, m, self.n)
                _call(self._lib, self._lib.synbit_coop_matmul_weights(self._device, self._id, a.ctypes.data,
                                                                      m, self.k, self.n, c.ctypes.data))
        else:
            c = matmul_int8(a, self._host, backend=self.backend)
        return _finish(c, requant, (a, *self._check) if verify else None)

    def _free(self):
        for x in self._bufs:
            x.free()
        self._bufs = []

    def close(self):
        self._free()
        self._w = self._check = None
        if self._id is not None:
            _call(self._lib, self._lib.synbit_coop_weights_free(self._device, self._id))
            self._id = None
        self._host, self.backend = None, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
