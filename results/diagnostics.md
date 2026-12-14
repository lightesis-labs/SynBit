# Chi phí của log và gỡ lỗi

Số liệu thô: `results/diagnostics.json`. Cách chạy lại: `python bench/diagnostics_bench.py`.

Máy: Windows 11 (10.0.26300), Python 3.14.5, NumPy 2.5.4, một card NVIDIA chạy CUDA (đường `gpu`). Mỗi dòng là trung vị của 31 lần lặp (3 lần với đường lỗi). Không hạt giống ngẫu nhiên: đầu vào là `arange`.

## Đường chạy tốt (không lỗi)

`Session._call` với bộ đếm thật so với cùng lời gọi khi hàm đếm bị thay bằng hàm rỗng. Đơn vị µs.

| backend | n | có đếm | không đếm | dao động |
|---|---|---|---|---|
| cpu | 1024 | 303 | 382 | 417 |
| cpu | 1 048 576 | 1 564 355 | 1 669 513 | 1 959 818 |
| gpu | 1024 | 211 | 168 | 4275 |
| gpu | 1 048 576 | 8219 | 9092 | 12 975 |

Một lần `COUNTERS.add` ≈ 0,97 µs. Mọi chênh lệch trên đều nhỏ hơn dao động giữa các lần lặp, nghĩa là **chưa đo được chi phí** (kết quả gần với "không đáng kể", không phải "bằng 0"). Nhân GPU không đổi một byte.

## Đường lỗi (trả một lần khi lỗi)

| việc | cỡ | thời gian |
|---|---|---|
| định vị lỗi, lỗi ở luồng cuối, nhân 1 lệnh | 1024 luồng | 4,5 ms |
| | 16 384 luồng | 60,6 ms |
| | 65 536 luồng | 196,7 ms |
| ghi gói tái hiện | 1 MiB | 4,2 ms |
| | 64 MiB | 149,9 ms |

Kiểm tra trên CUDA thật (`Runner(mode="rust")`, 8 luồng, mảng 5 phần tử): báo `index out of bounds (thread 5, pc 0)` và ghi một tệp gói.

## Điều chưa đo

- Vulkan và máy AMD/Intel.
- Nhân dài (hàng trăm lệnh): thời gian định vị tăng theo số lệnh.
- Đo bật/tắt `logging` ở mức DEBUG: mã chỉ gọi `log.warning` trên đường lỗi, đường tốt không gọi log nào.
