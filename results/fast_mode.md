# Chế độ nhanh tự chọn (`fast=True`)

## Kế hoạch

- Mặc định giữ nguyên: kết quả giống hệt từng bit, mã PTX sinh ra không đổi một ký tự.
- Bật `fast=True` chỉ tác dụng với card NVIDIA (CUDA, `backend="gpu"`):
  - cho phép card gộp phép nhân và phép cộng thành một lệnh (FMA);
  - phép chia số thực dùng `div.full.f32` (sai tối đa 2 đơn vị ở chữ số cuối, đủ mọi dải số).
- Chỉ là tuỳ chọn lúc chạy, **không** lưu vào bitmap, không đổi mã lệnh hay định dạng.
- Kiểm tra an toàn (ngoài mảng, quá số vòng lặp) giữ nguyên.

## Tình huống dễ lỗi (đều có kiểm thử ở `tests/test_fast_mode.py`)

| Tình huống | Cách xử lý |
| --- | --- |
| `fast` không phải đúng/sai (`1`, `"yes"`, `None`) | Từ chối |
| `fast=True` với `backend` CPU hoặc Vulkan | Từ chối, không âm thầm chạy chậm |
| `fast=True` mà vẫn bật so với CPU (`verify`) | Từ chối: hai kết quả không còn giống từng bit |
| Cùng bài, gọi lẫn thường và nhanh (kể cả nhiều luồng) | Bộ nhớ đệm tách riêng, không lấy nhầm của nhau |
| Số luồng 0 | Trả kết quả rỗng như cũ |
| Số đặc biệt khi chia (0, −0, ∞, NaN, rất lớn, rất nhỏ) | Cùng loại kết quả như chế độ thường |
| Bài chỉ có số nguyên | Kết quả giống hệt |
| Ngoài mảng / lặp quá số vòng | Vẫn báo lỗi |
| Chương trình, bitmap đã lưu từ trước | Không đổi, chạy như cũ |

## Số đo

Máy: RTX 4070, trình điều khiển 610.88, Windows 11, Python 3.14.5, hạt giống 2026.
Mỗi số là trung vị của 61 lần chạy riêng phần tính trên card (dữ liệu đã nằm sẵn trên card),
hai chế độ chạy xen kẽ. Nguồn: `results/fast_mode.json`.

| Bài | Thường (ms) | Nhanh (ms) | Nhanh hơn | Số kết quả khác đi | Lệch tương đối lớn nhất |
| --- | --- | --- | --- | --- | --- |
| Mandelbrot 2048×2048 (trả số nguyên) | 1,093 | 0,965 | 1,13 lần | 9.390 / 4.194.304 | không tính |
| 16.384 vật thể, một trục | 3,479 | 3,324 | 1,05 lần | 11.086 / 16.384 | 0,00024 |
| Đa thức 64 vòng, 4 triệu | 0,179 | 0,174 | 1,03 lần | 1.008.312 / 4.194.304 | 0,00000057 |
| a·x+y, 16 triệu | 0,490 | 0,493 | không đổi | 0 | 0 |
| Nhân ma trận 1024 | 2,447 | 2,432 | 1,01 lần | 349.730 / 1.048.576 | 0,00000036 |

Lần đo trước đó cho Mandelbrot 1,14 lần và 16.384 vật thể 1,06 lần; các bài còn lại như trên.

Kết luận: **lợi ích nhỏ, từ 0 đến khoảng 14%**, và chỉ ở bài tính số thực nặng. Đây là thời gian
của riêng phần tính; gọi qua `Session` còn thêm chi phí cố định không đổi, nên tỉ lệ nhanh hơn
thực tế còn thấp hơn (chưa đo riêng).

Đo lại:

    python bench/fast_mode_bench.py
    python -m unittest tests.test_fast_mode

## Điều đã thử mà không có tác dụng

- Căn bậc hai gần đúng (`sqrt.approx`): không nhanh hơn, nên giữ `sqrt.rn`.
- Chia gần đúng (`div.approx`): chỉ hơn `div.full` khoảng 3% mà sai lớn khi số chia rất lớn.
- Bài đọc/ghi bộ nhớ là chính (a·x+y): trình dịch của card **không** gộp nhân và cộng khi giữa hai
  phép có lệnh kiểm tra ngoài mảng, nên không nhanh hơn và kết quả không đổi (nếu gộp thì
  2.621.899 trong 16 triệu giá trị sẽ khác).
- Với phép tính nằm hẳn trong thanh ghi thì card có gộp thật: `a*b+c` cho ra 2⁻¹¹ ở chế độ
  thường và 2⁻¹¹+2⁻²⁴ ở chế độ nhanh.

## Chưa làm

- Vulkan và CPU không có chế độ nhanh.
- Chưa có ở gọi theo lô, nối tầng, gộp/quét, dòng lệnh và cổng MCP.
