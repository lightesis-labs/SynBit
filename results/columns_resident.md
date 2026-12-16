# Giữ cột trên card giữa các lần gọi

Ngày đo: 2026-12-15. RTX 4070, Windows 11, tệp nằm trong bộ đệm hệ điều hành, 7 lần đo lấy số giữa, kết quả luôn bằng kết quả chuẩn.
Lệnh: `PYTHONIOENCODING=utf-8 .venv-duel\Scripts\python bench\columns_resident.py` (mã: `bench/columns_resident.py`).
Bài: lọc x>0, bình phương, cộng. "Đọc tệp mỗi lần" = `streaming.reduce` khúc 4M, đọc thẳng đĩa.

| Số dòng | Đọc tệp mỗi lần | Tải lên card một lần | Mỗi câu khi đã nằm sẵn | Hoà vốn |
|---|---|---|---|---|
| 16,7 triệu | 20,8 ms | 21,4 ms | 0,4 ms | sau 1,0 câu |
| 67 triệu | 69,3 ms | 90,3 ms | 0,9 ms | sau 1,3 câu |

## Rút ra
- Cơ chế giữ dữ liệu trên card đã có sẵn (`blocks.put`); chỉ cần dùng khi một cột được hỏi từ 2 lần trở lên: mỗi câu sau đó nhanh hơn 50–75 lần (0,4–0,9 ms so với 21–69 ms).
- Dùng một lần thì không có lợi: tải lên tốn bằng hoặc hơn đọc thẳng.
- Giới hạn: cột phải vừa bộ nhớ card; chưa có bộ nhớ đệm tự động theo tệp (người gọi tự `put` và tự `free`). Đây là việc có thể làm tiếp: giữ cột theo (đường dẫn, thời điểm sửa) với hạn mức dung lượng.
- Chưa đo tệp lạnh; số liệu có thể dao động vài chục phần trăm khi máy bận.

## Bộ đệm cột tự động (`synbit/column_cache.py`, `streaming.*(cache=...)`)
Đo lại cùng lệnh (số dao động vài chục phần trăm giữa các lần chạy):

| Số dòng | Câu đầu (tải lên) | Các câu sau (trúng bộ đệm) | Đọc tệp mỗi lần |
|---|---|---|---|
| 16,7 triệu | 27,3 ms | 0,8 ms | 24,1 ms |
| 67 triệu | 125,7 ms | 1,9 ms | 80,0 ms |

- Cách dùng: `cache = ColumnCache(max_bytes)`, rồi truyền `cache=cache` cho `streaming.reduce/count/collect`.
- Cột lớn hơn hạn mức, hoặc không còn chỗ (các cột khác đang được dùng): tự chạy theo cách đọc từng khúc, cùng kết quả.
- Khoá gồm thời điểm sửa và kích thước tệp; ghi lại tệp thì đọc lại, bản cũ bị bỏ.
- **Không dùng bộ đệm cho phép cộng số thực (f32 `add`)**: bit kết quả phụ thuộc thứ tự cộng theo khúc, đọc cả cột một lần sẽ cho bit khác (quy tắc dự án: kết quả giống nhau trên mọi đường). Cộng số nguyên, min/max, đếm, thu thập: kết quả giống hệt.
- Giới hạn đã biết: tải lên một cột đi qua RAM máy chủ một lần; mọi lần tải chạy dưới một khoá nên các lời gọi khác chờ; chỉ cột/`.npy` theo đường dẫn mới được đệm (mảng trong RAM thì không). Kiểm thử: `tests/test_column_cache.py` (CUDA; chưa chạy trên Vulkan vì test chọn card đầu tiên).
