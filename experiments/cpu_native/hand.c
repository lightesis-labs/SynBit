/* Hand-written AVX2 versions of two SynBit kernels, the yardstick of kernel_bench.py.
 *
 * Same f32 arithmetic in the same order as bench/benchgame/synbit/{mandelbrot,spectralnorm}.py, so
 * the results must be the same bits. No bounds checks and no jump budget: that is what SynBit pays
 * for on top. Each takes the arguments of native.py's C entry point. */
#include <immintrin.h>
#include <stdint.h>
typedef uint32_t u32;

/* One SynBit thread = 32 pixels; here 8 neighbouring pixels share a register. */
int mandel(u32 n, const u32 *s, u32 *const *mem, const u32 *len, u32 *out, int workers) {
  const int size = (int)s[0], words = (int)s[1];
  const __m256 two = _mm256_set1_ps(2), four = _mm256_set1_ps(4), fsize = _mm256_set1_ps((float)size);
  #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
  for (int y = 0; y < (int)(n / words); ++y) {
    const __m256 ci = _mm256_set1_ps(2.0f * (float)y / (float)size - 1.0f);
    for (int w = 0; w < words; ++w) {
      u32 word = 0;
      for (int k = 0; k < 4; ++k) {
        const __m256i x = _mm256_add_epi32(_mm256_set1_epi32((w * 4 + k) * 8), _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0));
        const __m256 cr = _mm256_sub_ps(_mm256_div_ps(_mm256_mul_ps(two, _mm256_cvtepi32_ps(x)), fsize), _mm256_set1_ps(1.5f));
        __m256 zr = _mm256_setzero_ps(), zi = zr, tr = zr, ti = zr;
        __m256 in = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        for (int i = 0; i < 50; ++i) {
          /* A pixel that left can only be tested again with the values it left with: keep `in`. */
          zi = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(two, zr), zi), ci);
          zr = _mm256_add_ps(_mm256_sub_ps(tr, ti), cr);
          tr = _mm256_mul_ps(zr, zr);
          ti = _mm256_mul_ps(zi, zi);
          in = _mm256_and_ps(in, _mm256_cmp_ps(_mm256_add_ps(tr, ti), four, _CMP_LE_OQ));
          if (!_mm256_movemask_ps(in)) break;
        }
        in = _mm256_and_ps(in, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(size), x)));
        word |= (u32)_mm256_movemask_ps(in) << (8 * k);
      }
      out[y * words + w] = word;
    }
  }
  return 0;
}

/* `WAYS` registers side by side hide the latency of the additions. */
enum { WAYS = 4, TOGETHER = 8 * WAYS };
static inline void spectral(u32 n, const float *x, int size, u32 *out, int workers, int transposed) {
  #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
  for (u32 block = 0; block < (n + TOGETHER - 1) / TOGETHER; ++block) {
    const u32 first = block * TOGETHER;
    const __m256i one = _mm256_set1_epi32(1);
    __m256i t[WAYS];
    __m256 sum[WAYS], c[WAYS];
    for (int v = 0; v < WAYS; ++v) {
      t[v] = _mm256_add_epi32(_mm256_set1_epi32((int)first + 8 * v), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
      sum[v] = c[v] = _mm256_setzero_ps();
    }
    for (int j = 0; j < size; ++j) {
      const __m256i column = _mm256_set1_epi32(j);
      const __m256 xj = _mm256_set1_ps(x[j]);
      for (int v = 0; v < WAYS; ++v) {
        const __m256i ij = _mm256_add_epi32(t[v], column);
        /* ij * (ij + 1) is never negative below the sizes used here, so // 2 is a shift. */
        const __m256i half = _mm256_srai_epi32(_mm256_mullo_epi32(ij, _mm256_add_epi32(ij, one)), 1);
        const __m256i a = _mm256_add_epi32(_mm256_add_epi32(half, transposed ? column : t[v]), one);
        const __m256 y = _mm256_sub_ps(_mm256_div_ps(xj, _mm256_cvtepi32_ps(a)), c[v]);
        const __m256 z = _mm256_add_ps(sum[v], y);
        c[v] = _mm256_sub_ps(_mm256_sub_ps(z, sum[v]), y);
        sum[v] = z;
      }
    }
    float row[TOGETHER];
    for (int v = 0; v < WAYS; ++v) _mm256_storeu_ps(row + 8 * v, sum[v]);
    for (u32 l = 0; l < TOGETHER && first + l < n; ++l) ((float *)out)[first + l] = row[l];
  }
}
int times_a(u32 n, const u32 *s, u32 *const *mem, const u32 *len, u32 *out, int workers) {
  spectral(n, (const float *)mem[0], (int)len[0], out, workers, 0);
  return 0;
}
int times_at(u32 n, const u32 *s, u32 *const *mem, const u32 *len, u32 *out, int workers) {
  spectral(n, (const float *)mem[0], (int)len[0], out, workers, 1);
  return 0;
}
