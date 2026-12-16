# SynBit trên CPU so với Python và Node.js (đo sơ bộ, 14/12/2026)

**Đây là số ước chừng bậc độ lớn, không phải phép đo công bằng tuyệt đối.** Nguyên nhân: Python và Node chạy trên máy Windows
(i5-13600K, 20 luồng, Python 3.14.5, Node của máy), một luồng, chương trình thuần viết đơn giản (f64, không dùng NumPy).
SynBit + ISPC lấy từ [ispc_vs_rust.md](ispc_vs_rust.md) (Docker/Linux, 16 luồng, f32). Rust cũng lấy từ đó.
Python/Node đo ở cỡ nhỏ rồi nhân theo N² (cả hai bài có thời gian tỉ lệ N²).

Mã: `bench/cpu_vs_py_node/` (`m.py`, `m.js` = mandelbrot 50 vòng; `s.py`, `s.js` = spectral-norm 10 lần lặp).
Đáp số giống nhau giữa Python và Node (mandelbrot 397380 điểm ở cỡ 1000; spectral-norm 1,2742240 ở cỡ 300/1500).

| Bài | Python (1 luồng) | Node.js (1 luồng) | SynBit + ISPC (16 luồng) | Rust |
|---|---|---|---|---|
| mandelbrot 16000 | ~1700 s (đo 6,8 s ở cỡ 1000) | ~11 s (đo 0,69 s ở cỡ 4000) | ~1,0 s | 0,16 s |
| spectral-norm 5500 | ~145 s (đo 0,43 s ở cỡ 300) | ~1,3 s (đo 0,094 s ở cỡ 1500) | 0,5–0,8 s | 0,14 s |

- SynBit nhanh hơn Python thuần khoảng 200–1700 lần; nhanh hơn Node 2–11 lần, **nhưng SynBit dùng 16 luồng còn Node 1 luồng**,
  nên trên mỗi nhân hai bên cùng cỡ (Node không thua nhiều).
- Chưa đo: Python + NumPy, Node đa luồng, fannkuch-redux, và chưa chạy cả ba trên cùng một môi trường.
