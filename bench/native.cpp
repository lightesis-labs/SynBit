// CPU baselines. Built by run_bench.py with: zig c++ -O3 -march=native -ffp-contract=off
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#define API extern "C" __declspec(dllexport)

template <class F> static void parallel(int threads, F f) {
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; ++t) pool.emplace_back(f, t);
    f(0);
    for (auto &th : pool) th.join();
}

// hand out small pieces of work so fast cores do more of them
template <class F> static void chunks(int threads, int64_t n, int64_t step, F f) {
    std::atomic<int64_t> next{0};
    parallel(threads, [&](int) {
        for (int64_t b; (b = next.fetch_add(step)) < n;) f(b, std::min(n, b + step));
    });
}

static int mandel_one(float cx, float cy, int limit) {
    float x = 0, y = 0; int n = 0;
    while (n < limit && x * x + y * y <= 4.0f) {
        float nx = x * x - y * y + cx;
        y = 2.0f * x * y + cy; x = nx; ++n;
    }
    return n;
}

API void mandel(int32_t *out, int width, int64_t n, float x0, float y0, float sx, float sy, int limit, int threads) {
    chunks(threads, n, 256, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i)
            out[i] = mandel_one(x0 + (float)(i % width) * sx, y0 + (float)(i / width) * sy, limit);
    });
}

// 8 pixels per instruction (AVX2), no fused multiply-add so results match exactly
API void mandel_avx2(int32_t *out, int width, int64_t n, float x0, float y0, float sx, float sy, int limit, int threads) {
    chunks(threads, n, 256, [&](int64_t b, int64_t e) {
        const __m256 four = _mm256_set1_ps(4.0f), two = _mm256_set1_ps(2.0f);
        int64_t i = b;
        for (; i + 8 <= e; i += 8) {
            float c[8], d[8];
            for (int k = 0; k < 8; ++k) {
                c[k] = x0 + (float)((i + k) % width) * sx;
                d[k] = y0 + (float)((i + k) / width) * sy;
            }
            __m256 cx = _mm256_loadu_ps(c), cy = _mm256_loadu_ps(d);
            __m256 x = _mm256_setzero_ps(), y = _mm256_setzero_ps();
            __m256i count = _mm256_setzero_si256();
            __m256 alive = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            for (int it = 0; it < limit; ++it) {
                __m256 xx = _mm256_mul_ps(x, x), yy = _mm256_mul_ps(y, y);
                alive = _mm256_and_ps(alive, _mm256_cmp_ps(_mm256_add_ps(xx, yy), four, _CMP_LE_OQ));
                if (_mm256_testz_ps(alive, alive)) break;
                count = _mm256_sub_epi32(count, _mm256_castps_si256(alive));
                __m256 nx = _mm256_add_ps(_mm256_sub_ps(xx, yy), cx);
                y = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(two, x), y), cy);
                x = nx;
            }
            _mm256_storeu_si256((__m256i *)(out + i), count);
        }
        for (; i < e; ++i)
            out[i] = mandel_one(x0 + (float)(i % width) * sx, y0 + (float)(i / width) * sy, limit);
    });
}

API int64_t scan(const int32_t *data, int64_t n, int32_t target, int threads) {
    std::atomic<int64_t> best{n};
    chunks(threads, n, 1 << 18, [&](int64_t b, int64_t e) {
        if (b >= best.load()) return;
        const int32_t *p = std::find(data + b, data + e, target);
        if (p != data + e) {
            int64_t at = p - data, cur = best.load();
            while (at < cur && !best.compare_exchange_weak(cur, at)) {}
        }
    });
    return best.load() == n ? -1 : best.load();
}

API void lookup(const int32_t *data, int64_t n, const int32_t *q, int32_t *out, int64_t nq, int threads) {
    chunks(threads, nq, 4096, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i)
            out[i] = (int32_t)(std::lower_bound(data, data + n, q[i]) - data);
    });
}

API void sort_std(uint32_t *keys, int64_t n) { std::sort(keys, keys + n); }

// multi-threaded radix sort, 8 bits per pass
API void sort_radix(uint32_t *keys, uint32_t *tmp, int64_t n, int threads) {
    std::vector<int64_t> hist((size_t)threads * 256);
    uint32_t *src = keys, *dst = tmp;
    for (int shift = 0; shift < 32; shift += 8) {
        std::fill(hist.begin(), hist.end(), 0);
        parallel(threads, [&](int t) {
            int64_t local[256] = {0};
            for (int64_t i = n * t / threads, e = n * (t + 1) / threads; i < e; ++i)
                ++local[(src[i] >> shift) & 255];
            std::memcpy(&hist[(size_t)t * 256], local, sizeof local);
        });
        int64_t total = 0;
        for (int d = 0; d < 256; ++d)
            for (int t = 0; t < threads; ++t) {
                int64_t c = hist[(size_t)t * 256 + d];
                hist[(size_t)t * 256 + d] = total; total += c;
            }
        parallel(threads, [&](int t) {
            int64_t local[256];
            std::memcpy(local, &hist[(size_t)t * 256], sizeof local);
            for (int64_t i = n * t / threads, e = n * (t + 1) / threads; i < e; ++i)
                dst[local[(src[i] >> shift) & 255]++] = src[i];
        });
        std::swap(src, dst);
    }
}

// N-queens: bitmask backtracking, the standard fast CPU form.
static uint64_t queens(int row, int n, uint32_t cols, uint32_t d1, uint32_t d2) {
    uint32_t open = ~(cols | d1 | d2) & ((1u << n) - 1);
    if (row == n - 1) return __builtin_popcount(open);
    uint64_t found = 0;
    while (open) {
        uint32_t bit = open & (0u - open);
        open ^= bit;
        found += queens(row + 1, n, cols | bit, (d1 | bit) << 1, (d2 | bit) >> 1);
    }
    return found;
}

API int64_t nqueens(int n, int threads) {
    if (threads <= 1) return (int64_t)queens(0, n, 0, 0, 0);
    struct Start { uint32_t cols, d1, d2; };
    std::vector<Start> starts{{0, 0, 0}};
    const int split = 4;                       // hand out the trees below row 4
    for (int row = 0; row < split; ++row) {
        std::vector<Start> next;
        for (Start s : starts)
            for (uint32_t open = ~(s.cols | s.d1 | s.d2) & ((1u << n) - 1); open; open &= open - 1) {
                uint32_t bit = open & (0u - open);
                next.push_back({s.cols | bit, (s.d1 | bit) << 1, (s.d2 | bit) >> 1});
            }
        starts.swap(next);
    }
    std::atomic<uint64_t> total{0};
    chunks(threads, (int64_t)starts.size(), 4, [&](int64_t b, int64_t e) {
        uint64_t found = 0;
        for (int64_t i = b; i < e; ++i)
            found += queens(split, n, starts[i].cols, starts[i].d1, starts[i].d2);
        total += found;
    });
    return (int64_t)total.load();
}
