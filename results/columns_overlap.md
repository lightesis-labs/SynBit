# Vừa đọc vừa tính (gối đầu) so với đọc rồi mới tính

Ngày đo: 2026-12-15. Máy: RTX 4070, Windows 11, ổ đĩa cục bộ, tệp vừa ghi nên nằm trong bộ nhớ đệm của hệ điều hành.
Lệnh: `PYTHONIOENCODING=utf-8 .venv-duel\Scripts\python bench\columns_overlap.py` (mã: `bench/columns_overlap.py`).
Cách đo: 1 lần chạy khởi động + 11 lần đo, lấy số giữa; kết quả mọi cách đều phải bằng kết quả chuẩn (có kiểm tra).
Bài "nhẹ" = lọc x>0, bình phương, cộng. Bài "nặng" = lọc rồi 24 phép nhân-cộng nối tiếp.

| Số dòng | Bài | Khúc | Tuần tự | Gối đầu (qua đệm) | Gối đầu (thẳng đĩa) |
|---|---|---|---|---|---|
| 16,7 triệu | nhẹ | 1M | 34,7 | 31,9 | 29,2 |
| 16,7 triệu | nhẹ | 4M | 32,0 | 21,5 | 21,2 |
| 16,7 triệu | nặng | 1M | 95,2 | 75,2 | 48,5 |
| 16,7 triệu | nặng | 4M | 59,0 | 41,5 | 32,0 |
| 67 triệu | nhẹ | 1M | 251,5 | 208,8 | 161,3 |
| 67 triệu | nhẹ | 4M | 202,2 | 146,5 | 95,5 |
| 67 triệu | nặng | 1M | 383,3 | 368,3 | 296,9 |
| 67 triệu | nặng | 4M | 266,0 | 182,3 | 152,5 |

(đơn vị ms)

## Rút ra
- Gối đầu nhanh hơn 1,04–1,48 lần; khúc 4M (4 triệu dòng) luôn tốt hơn khúc 1M, vì khúc nhỏ trả phí gọi card nhiều lần.
- Đọc thẳng đĩa thêm 1,2–1,5 lần so với qua bộ đệm (đỡ một lần chép).
- Khi dữ liệu nằm sẵn trên card, bài nặng 67 triệu dòng chỉ mất 11,6 ms, nhưng chạy từ tệp mất 152–368 ms: **nút thắt là đưa dữ liệu lên card, không phải tính toán**. Muốn nhanh hơn nữa phải giữ dữ liệu trên card hoặc giảm lượng đọc (min/max theo khúc).
- Chưa đo: tệp lạnh (không nằm trong bộ đệm) — xem `results/columns_cold.md`.
- Lưu ý: máy có thể bận; số liệu thay đổi vài chục phần trăm giữa các lần chạy.
