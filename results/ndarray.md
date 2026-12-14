# Số đo mảng nhiều chiều (2026-12-13)

Máy: RTX 4070, trình điều khiển 610.88, Windows 11, Python 3.14.5, NumPy 2.5.4. Ma trận vuông f32,
seed 2026, trung vị 15 lần (ms), bỏ lần chạy đầu, `verify=False`. **Máy đang dùng chung** (nhiều phiên
khác chạy kiểm thử và build) nên số dao động mạnh giữa các lượt.

Lặp lại: `PYTHONPATH=. python bench/ndarray_bench.py 15`. Số thô: `results/ndarray_bench.json`.

"Chuỗi" là `(a@b + a) * b`, đọc kết quả cuối.

| Cạnh | Phép | NumPy | CUDA | Vulkan |
|---|---|---|---|---|
| 256 | nhân ma trận | 0,17 | 0,37 | 0,51 |
| 256 | chuỗi | 0,18 | 0,92 | 1,22 |
| 1024 | nhân ma trận | 45,0 | 18,0 | 16,3 |
| 1024 | chuỗi | 56,9 | 19,8 | 18,7 |
| 1024 | cộng theo cột | 0,79 | 1,05 | 3,55 |
| 1024 | cộng theo hàng | 2,02 | 0,67 | 3,51 |
| 1024 | chuyển vị rồi cộng | 12,0 | 11,2 | 12,6 |
| 2048 | nhân ma trận | 135,0 | 39,6 | 79,7 |
| 2048 | chuỗi | 196,3 | 57,1 | 119,4 |
| 2048 | cộng theo cột | 4,2 | 3,2 | 8,0 |
| 2048 | cộng theo hàng | 9,8 | 1,0 | 6,1 |
| 2048 | chuyển vị rồi cộng | 59,7 | 40,3 | 31,4 |

Kết quả nhân ma trận trên card khớp từng bit với bản cộng tuần tự (kiểm cả ba cỡ).

Lượt đo này có chương trình khác đang dùng card, nên số cao hơn lượt đối chứng dưới đây.

## Đối chứng bản cũ và bản mới

Chạy xen kẽ 5 lượt, mỗi lượt một tiến trình, lấy trung vị (ms). Cách đo ở `docs/PAPER_NOTES.md`.

| Phép | cũ | mới |
|---|---|---|
| CUDA 1024 nhân | 9,1 | 5,1 |
| CUDA 1024 chuỗi | 20,2 | 7,6 |
| CUDA 2048 nhân | 45,8 | 22,8 |
| CUDA 2048 chuỗi | 153,1 | 25,0 |
| Vulkan 1024 nhân | 9,5 | 7,6 |
| Vulkan 1024 chuỗi | 23,5 | 8,3 |
| Vulkan 2048 nhân | 85,6 | 29,2 |
| Vulkan 2048 chuỗi | 200,9 | 31,3 |

## Đọc số

- Card **nhanh hơn NumPy** ở nhân ma trận và chuỗi phép tính cỡ 1024 trở lên.
- Ma trận nhỏ (256) NumPy vẫn nhanh hơn, vì mỗi lời gọi lên card có chi phí cố định.
- Máy dùng chung nên số dao động mạnh giữa các lượt; chỉ so sánh các số đo xen kẽ trong cùng một lượt.
- Nhân ma trận cỡ 1024 trở lên chia khối 4×4 và kết quả trung gian nằm trên card; cả hai chỉ có khi
  `verify=False`. Thứ tự cộng từng ô không đổi.

## Đã cải tiến

1. **Bỏ việc thừa sau mỗi kernel** (`synbit/agent.py`). Trước đây mỗi lần chạy còn: chép rồi băm lại
   cả các mảng đầu vào kernel chỉ đọc (ma trận 16 MB bị băm lại mỗi phép), tính thống kê trên toàn bộ
   kết quả dù lớp mảng không dùng, và chép thêm một lần kết quả vừa tải về. Nay mảng chỉ đọc giữ nguyên
   handle; `Session.run(..., stats=False)` bỏ thống kê (lớp mảng và scan/reduce dùng); kết quả kernel
   không chép thêm. Đo lẻ một lần trên CUDA, cỡ 2048: nhân ma trận 120 → 47 ms, cộng theo cột 21 → 2 ms,
   chuyển vị rồi cộng 95 → 22 ms.
2. Cộng theo cột trước đây chuyển vị (tạo bản sao) rồi mới cộng. Đọc thẳng theo bước nhảy bớt một
   kernel: cỡ 1024 trên CUDA 122 → 20 ms, cỡ 2048 289 → 57 ms (hai lượt đo khác nhau, máy dùng chung).
3. Nhớ kernel đã dịch: trước đây mỗi lời gọi dịch lại mã nguồn (khoảng 2 ms, kernel khối hơn 6 ms).
4. Nhân ma trận theo khối 4×4 và giữ kết quả trên card (bảng đối chứng ở trên).
