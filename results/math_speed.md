# Tốc độ thư viện hàm toán của SynBit

Tạo bởi `bench/math_bench.py` (xem đầu file để biết cách chạy lại). Thời gian tính bằng ms, lấy lần nhanh nhất trong 5 lần sau 1 lần chạy nóng máy (máy dùng chung với việc khác nên trung vị bị kéo lên); số ngẫu nhiên cố định (seed 7).

Môi trường: Python 3.14.5, NumPy 2.5.5, Windows-11-10.0.26300-SP0, GPU NVIDIA GeForce RTX 4070, 610.88.

- `numpy`: hàm NumPy float32, một luồng CPU.
- `cuda res`: chạy trên GPU CUDA khi dữ liệu đã nằm sẵn trên GPU; xếp 20 lần phóng liên tiếp rồi chờ một lần, lấy trung bình mỗi lần.
- `vk kernel`: thời gian phần nhân do Vulkan báo (chỉ phía GPU).
- `rust-cpu`: bộ chạy tham chiếu bằng Rust trên CPU, đo ở n = 65,536 rồi đổi ra ns trên một phần tử.
- `plain`: cùng hình dạng kernel nhưng chỉ một phép nhân cộng (x*x+1.0), tức chi phí mọi thứ trừ hàm.
- `ulp`: sai số lớn nhất so với NumPy float32 (đơn vị ulp, chỉ tính giá trị hữu hạn); `sai số tương đối` tính trên cùng các giá trị.

## n = 262,144

| hàm | số lệnh | numpy | cuda res | vk kernel | rust-cpu (ns/phần tử) | cuda res so với numpy | ulp lớn nhất | sai số tương đối |
|---|---|---|---|---|---|---|---|---|
| plain | 7 | 0.55 | 0.02 | 0.01 | 391 | 35.1x | - | - |
| sqrt | 150 | 0.27 | 0.02 | 0.02 | 518 | 17.1x | 1 | 1.2e-07 |
| exp | 208 | 1.07 | 0.03 | 0.01 | 2,323 | 32.9x | 2 | 1.9e-07 |
| log | 195 | 1.56 | 0.03 | 0.01 | 1,837 | 48.4x | 1 | 1.2e-07 |
| sin | 105 | 1.08 | 0.03 | 0.01 | 1,728 | 32.6x | 1 | 1.2e-07 |
| cos | 105 | 1.21 | 0.04 | 0.01 | 1,820 | 31.0x | 1 | 1.2e-07 |
| tan | 192 | 8.49 | 0.03 | 0.01 | 1,856 | 266.4x | 3 | 2.4e-07 |
| pow | 466 | 5.46 | 0.05 | 0.02 | 3,405 | 101.5x | 14 | 9.7e-07 |

## n = 4,194,304

| hàm | số lệnh | numpy | cuda res | vk kernel | rust-cpu (ns/phần tử) | cuda res so với numpy | ulp lớn nhất | sai số tương đối |
|---|---|---|---|---|---|---|---|---|
| plain | 7 | 40.36 | 0.12 | 0.05 | 1,680 | 347.9x | - | - |
| sqrt | 150 | 26.19 | 0.11 | 0.33 | 2,565 | 243.0x | 1 | 1.2e-07 |
| exp | 208 | 33.01 | 0.20 | 0.05 | 1,671 | 164.6x | 3 | 2.5e-07 |
| log | 195 | 32.91 | 0.07 | 0.13 | 1,178 | 465.2x | 1 | 1.2e-07 |
| sin | 105 | 24.93 | 0.05 | 0.05 | 1,284 | 528.1x | 1 | 1.2e-07 |
| cos | 105 | 26.39 | 0.15 | 0.05 | 1,602 | 179.0x | 6 | 3.6e-07 |
| tan | 192 | 80.11 | 0.08 | 0.14 | 1,565 | 1,054.0x | 4 | 3.2e-07 |
| pow | 466 | 129 | 0.17 | 0.21 | 3,874 | 770.4x | 15 | 1.0e-06 |

Ghi chú: kết quả của CPU, CUDA và Vulkan phải giống nhau từng bit, nếu khác thì script dừng. Ở `sin`, `cos`, `tan` sai số đo theo ulp bị phóng đại ở chỗ kết quả gần 0 (một ulp rất nhỏ), và `tan` có sai số lớn gần các điểm cực; độ chính xác tuyệt đối nằm trong `docs/FUNCTIONS.md`. `rust-cpu` gồm cả thời gian đổi mảng sang JSON nên chỉ để so cỡ độ lớn.
