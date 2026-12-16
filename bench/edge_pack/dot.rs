use std::arch::x86_64::*;

/// out[i] = tích vô hướng nguyên của hàng i (int8, dim chia hết cho 16) với câu hỏi int16.
#[no_mangle]
#[target_feature(enable = "avx2")]
pub unsafe extern "C" fn dot_rows(rows: *const i8, n: usize, dim: usize, q: *const i16, out: *mut i32) {
    for i in 0..n {
        let row = rows.add(i * dim);
        let mut sum = _mm256_setzero_si256();
        for j in (0..dim).step_by(16) {
            let a = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(j) as *const __m128i));
            let b = _mm256_loadu_si256(q.add(j) as *const __m256i);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(a, b));
        }
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, sum);
        *out.add(i) = lanes.iter().sum();
    }
}
