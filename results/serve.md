# SynBit phục vụ theo lô so với Node

Máy: Windows-11-10.0.26300-SP0; Python 3.14.5; Node (`node --version`: v24.12.0).
Bảng tra 16,777,216 số, 1,048,576 yêu cầu, hạt giống 2024. Trung vị 3 lần sau 1 lần chạy nóng.
Chưa có mạng: chỉ đo phần tính toán và gom lô. Mọi đáp án được so khớp với NumPy.

| Cách chạy | Thời gian (ms) | Yêu cầu / giây |
|---|---:|---:|
| NumPy searchsorted (1 thread) | 181.2 | 5,787,466 |
| Node, 1 thread | 694.8 | 1,509,218 |
| Node, 20 worker threads | 198.0 | 5,295,675 |
| gpu batches 1024 | 141.4 | 7,418,001 |
| gpu batches 16384 | 19.8 | 53,016,488 |
| gpu batches 65536 | 9.5 | 109,923,997 |
| gpu batches 262144 | 5.5 | 190,421,676 |
| gpu single requests via python | 9992.4 | 104,938 |

Độ trễ khi rảnh (1 yêu cầu lẻ): p50 1.40 ms, p99 5.74 ms. Lô lớn nhất khi gửi lẻ: 65536.
