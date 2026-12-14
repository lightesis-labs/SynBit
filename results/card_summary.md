# Tóm tắt kết quả ngay trên card (2026-12-13)

## Đã đổi gì

Trước đây, mỗi lần `Session.run` mặc định đều tải cả mảng kết quả về máy rồi mới tính `stats` (min, max, tổng) và `head` (8 giá trị đầu). Nay với `backend="gpu"`, kết quả lớn nằm lại trên card, card tính phần tóm tắt và chỉ gửi về phần gộp (khoảng 0,2 byte cho mỗi phần tử). Mã: `synbit/card_summary.py`, `synbit/agent.py`.

Kết quả trả về giống hệt từng bit so với cách cũ.

## Làm sao giữ được giống hệt

- Số nguyên: cộng theo thứ tự nào cũng ra một tổng (dùng 64 bit).
- Số thực: tổng phụ thuộc thứ tự cộng. NumPy cộng theo cây chia đôi (mảng cắt thành khối tối đa 128 giá trị, mỗi khối cộng thành 8 tổng con). Card cộng từng khối đúng thứ tự đó bằng số thực 64 bit, máy gộp các tổng khối theo đúng cây đó.
- NumPy không hứa giữ thứ tự này. Vì vậy mỗi tiến trình tự kiểm một lần; nếu NumPy đổi cách cộng thì số thực tự quay về cách cũ (tải về rồi tính).
- Đoạn mã chạy trên card viết thẳng bằng PTX nên không cần bộ dịch CUDA.

## Trường hợp vẫn tải về như cũ

- Kết quả nhỏ hơn 131.072 phần tử (`MIN_VALUES`).
- Số thực có vô cực hoặc NaN; hoặc min/max bằng 0 khi mảng có cả `+0` và `-0`.
- Kernel có ghi vào mảng, `verify="full"`, `backend="cpu"` hoặc `"vulkan"`.
- Số phần tử không lớn hơn `verify_threads` khi đang bật kiểm lại.

## Đo

Máy: RTX 4070, driver 610.88, Windows 11 26300, NumPy 2.5.5, card rảnh (0%) lúc bắt đầu. Lệnh:

```
PYTHONPATH=. python bench/card_summary_bench.py
```

Kernel `a[t] + c`, hạt giống 2026, mặc định `verify` và `stats` bật, mỗi lời gọi một số `c` mới (không dùng kết quả đã lưu), hai cách chạy xen kẽ, trung vị 7 lần, hai cách phải trả lời giống nhau. Số thô: `results/card_summary.json`. Đơn vị ms:

| Số phần tử | i32 cũ | i32 mới | f32 cũ | f32 mới |
|---:|---:|---:|---:|---:|
| 4.096 | 0,13 | 0,21 | 0,19 | 0,31 |
| 16.384 | 0,18 | 0,21 | 0,19 | 0,28 |
| 65.536 | 0,33 | 0,25 | 0,40 | 0,31 |
| 131.072 | 0,63 | 0,27 | 0,73 | 0,34 |
| 262.144 | 1,24 | 0,51 | 1,51 | 0,62 |
| 524.288 | 2,07 | 0,75 | 2,65 | 1,03 |
| 1.048.576 | 3,50 | 1,14 | 5,40 | 1,28 |
| 4.194.304 | 16,2 | 3,39 | 30,4 | 4,42 |
| 16.777.216 | 70,3 | 14,8 | 101,5 | 16,3 |

- Từ 131.072 phần tử trở lên nhanh hơn 2–7 lần.
- Kết quả âm tính: ở 16 nghìn phần tử trở xuống cách cũ nhanh hơn (ít dữ liệu, không bõ công chạy thêm trên card). Ở 65 nghìn cách mới nhỉnh hơn một chút; ngưỡng đặt ở 131.072 cho chắc.
- Số tuyệt đối thay đổi giữa các lượt đo (16 triệu, cách cũ: 70–106 ms); chỉ so hai cột trong cùng lượt.

## Chưa làm

- Ở 16 triệu phần tử, phần lớn thời gian còn lại (khoảng 14 ms, đo bằng cProfile) là chép cả mảng đầu vào cho bước kiểm lại trên CPU, dù bước này chỉ chạy 512 luồng đầu. Sửa được ở phần nối Rust (nhận mảng chỉ đọc).
- Vulkan chưa có phần tóm tắt trên card.
