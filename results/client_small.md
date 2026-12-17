# Phí cố định mỗi lần gọi nhỏ của thư viện Python (2026-12-17)

**Vấn đề:** ở `results/transport_split.md`, thư viện `ServerClient` chậm hơn máy khách
viết tay trên socket khoảng 160 µs mỗi lần gọi, bất kể gửi 1 hay 16.384 hàng. Với việc
nhẹ (phần tính chỉ ~80 µs) đây là phần lớn thời gian.

**Nguyên nhân:** `http.client` dựng đối tượng tiêu đề và phân tích đáp án bằng bộ đọc
email. Đo trực tiếp: phần thừa 136–184 µs, gần như không đổi theo cỡ mảng.

**Đã sửa:** `ServerClient` dùng `_FastConnection` (socket trực tiếp, cùng byte trên
đường truyền; hiểu Content-Length, chunked, và đáp án kết thúc bằng đóng kết nối). Đáp
án không đổi; không đổi giao thức; phía máy chủ không đổi.

## Số đo (trung vị mỗi lượt, 7 lượt xen kẽ, µs)

Lệnh: `cd server && cargo build --release`, rồi `PYTHONPATH=. python bench/client_small_bench.py`.
Tìm nhị phân 1 triệu số, `--backend gpu --max-wait-us 0 --pipeline-depth 1`, RTX 4070,
i5-13600K, Windows 11, Python 3.14.5. Máy không vắng.

| Số hàng | Thư viện trước | Thư viện sau | Phần thừa so với socket tay, trước → sau |
|---:|---:|---:|---:|
| 1 | 320 | 199 | 163 → 57 |
| 8 | 341 | 200 | 184 → 24 |
| 64 | 324 | 205 | 160 → 36 |
| 1.024 | 337 | 208 | 161 → 46 |
| 16.384 | 421 | 290 | 137 → 66 |

Hai lượt chạy cách nhau vài phút, mỗi lượt có socket tay đo cùng lúc (142–284 µs), nên
phần thừa là so trong cùng lượt. Thư viện nhanh hơn khoảng 1,45–1,65 lần ở việc nhỏ.

## Giới hạn
- Chưa đo `AsyncServerClient` (đã tự viết HTTP), Go, Node.
- Chưa đo qua mạng thật, Linux, máy vắng.
- Phần thừa còn lại 24–66 µs gồm cả kiểm đáp án bằng NumPy trong bench, đổi kiểu và cấp mảng.
- Kiểm thử: `tests/test_fast_connection.py` (chunked, không có độ dài, lỗi, nhiều đáp án
  trên một kết nối) cùng `test_client`, `test_aio`, `test_server` đều qua.
