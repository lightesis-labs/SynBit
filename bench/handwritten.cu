// The same algorithms written by hand in CUDA: the yardstick for the bitmap.
// No bounds checks. Not tuned to the last percent (vendor libraries sort faster).
typedef unsigned int u32;
#define IDX u32 t = blockIdx.x * blockDim.x + threadIdx.x; if (t >= count) return;

extern "C" __global__ void mandel(int *out, u32 count, int width, float x0, float y0, float sx, float sy, int limit) {
  IDX
  float cx = x0 + (float)(t % width) * sx, cy = y0 + (float)(t / width) * sy, x = 0.0f, y = 0.0f;
  int n = 0;
  while (n < limit && x * x + y * y <= 4.0f) {
    float nx = x * x - y * y + cx;
    y = 2.0f * x * y + cy; x = nx; ++n;
  }
  out[t] = n;
}

extern "C" __global__ void scan(int *out, u32 count, const int *data, u32 n, int target) {
  IDX
  for (u32 j = t; j < n; j += count)
    if (data[j] == target) { out[t] = (int)j; return; }
  out[t] = -1;
}

extern "C" __global__ void lookup(int *out, u32 count, const int *data, u32 n, const int *q) {
  IDX
  int v = q[t];
  u32 lo = 0, hi = n;
  while (lo < hi) {
    u32 mid = (lo + hi) >> 1;
    if (data[mid] < v) lo = mid + 1; else hi = mid;
  }
  out[t] = (int)lo;
}

extern "C" __global__ void histogram(const u32 *src, u32 n, u32 *hist, u32 shift, u32 block, u32 count) {
  IDX
  u32 c[16] = {0};
  u32 end = min(n, (t + 1) * block);
  for (u32 j = t * block; j < end; ++j) ++c[(src[j] >> shift) & 15];
  for (u32 d = 0; d < 16; ++d) hist[d * count + t] = c[d];
}

extern "C" __global__ void chunk_sum(const u32 *hist, u32 n, u32 *sums, u32 size, u32 count) {
  IDX
  u32 s = 0, end = min(n, (t + 1) * size);
  for (u32 j = t * size; j < end; ++j) s += hist[j];
  sums[t] = s;
}

extern "C" __global__ void prefix(u32 *sums, u32 n, u32 count) {
  IDX
  u32 total = 0;
  for (u32 k = 0; k < n; ++k) { u32 v = sums[k]; sums[k] = total; total += v; }
}

extern "C" __global__ void offsets(u32 *hist, u32 n, const u32 *sums, u32 size, u32 count) {
  IDX
  u32 s = sums[t], end = min(n, (t + 1) * size);
  for (u32 j = t * size; j < end; ++j) { u32 v = hist[j]; hist[j] = s; s += v; }
}

extern "C" __global__ void scatter(const u32 *src, u32 n, u32 *dst, const u32 *hist, u32 shift, u32 block, u32 count) {
  IDX
  u32 c[16];
  for (u32 d = 0; d < 16; ++d) c[d] = hist[d * count + t];
  u32 end = min(n, (t + 1) * block);
  for (u32 j = t * block; j < end; ++j) {
    u32 v = src[j];
    dst[c[(v >> shift) & 15]++] = v;
  }
}

// N-queens: thread t takes the first `split` rows from its base-n digits.
extern "C" __global__ void nqueens(u32 *out, u32 count, int n, int split) {
  IDX
  u32 cols = 0, d1 = 0, d2 = 0, code = t;
  for (int row = 0; row < split; ++row) {
    u32 bit = 1u << (code % n);
    code /= n;
    if ((cols | d1 | d2) & bit) { out[t] = 0; return; }
    cols |= bit; d1 = (d1 | bit) << 1; d2 = (d2 | bit) >> 1;
  }
  u32 all = (1u << n) - 1, found = 0;
  u32 open[16], sc[16], s1[16], s2[16];
  int sp = 0;
  sc[0] = cols; s1[0] = d1; s2[0] = d2; open[0] = ~(cols | d1 | d2) & all;
  while (sp >= 0) {
    if (split + sp == n - 1) { found += __popc(open[sp]); --sp; continue; }
    if (!open[sp]) { --sp; continue; }
    u32 bit = open[sp] & (0u - open[sp]);
    open[sp] ^= bit;
    u32 c = sc[sp] | bit, a = (s1[sp] | bit) << 1, b = (s2[sp] | bit) >> 1;
    ++sp;
    sc[sp] = c; s1[sp] = a; s2[sp] = b; open[sp] = ~(c | a | b) & all;
  }
  out[t] = found;
}
