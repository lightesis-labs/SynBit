# Nối hai bước trên card

Ngày đo: 2026-12-15, RTX 4070, Windows 11, 15 lần đo lấy số giữa, kết quả luôn bằng bản CPU.
Lệnh: `PYTHONIOENCODING=utf-8 .venv-duel\Scripts\python bench\chain_card.py` (mã: `bench/chain_card.py`).
Bài: bước 1 lọc x>0 rồi `x*3+1` (thu thập); bước 2 bình phương rồi cộng.

| Số dòng | Kết quả giữ trên card | Chép về máy giữa hai bước | Nhanh hơn |
|---|---|---|---|
| 65 536 | 0,61 ms | 3,65 ms | 6,0 lần |
| 1 048 576 | 0,91 ms | 5,48 ms | 6,0 lần |
| 16 777 216 | 0,79 ms | 23,67 ms | 29,9 lần |

## Rút ra
- Phần nối trên card đã có từ trước: trong thư viện (kết quả `collect` là `DeviceArray` đưa thẳng vào bước sau) và ở máy chủ (`--then`, xem `docs/PAPER_NOTES.md`, mục "Máy chủ nối nhiều chương trình").
- Chép về máy giữa hai bước làm chậm 6–30 lần, nên đừng gọi `get()` / `np.asarray` ở giữa chuỗi.
- **Con số 16 triệu dòng "lạ" đã có lời giải:** quét 1 nghìn → 67 triệu dòng (31 lần đo mỗi cỡ, số giữa): chuỗi hai bước giữ nguyên khoảng 0,5–0,9 ms từ 1 nghìn đến 16 triệu dòng, rồi mới tăng (0,77 ms ở 33 triệu, 1,08 ms ở 67 triệu, tức ~250 GB/s đầu vào). Đến 16 triệu dòng thời gian là phí cố định của vài lượt gọi card, chưa phải thời gian xử lý dữ liệu, nên 0,79 so với 0,91 chỉ là nhiễu (dao động ~±0,3 ms; có cỡ 4 triệu dòng đo ra 0,89).
- Bước 1 (`collect`) chạy lười: chỉ chạy khi bước sau cần. Đo "chỉ bước 1" rồi bỏ đi cho ra 0,17 ms ở mọi cỡ vì chưa chạy gì, nên phải đo cả chuỗi như trên.
- **Giảm phí cố định (2026-12-15):** số 0,5 ms không nằm ở số lượt gọi card (chuỗi đã gộp thành một kế hoạch ~3 lượt) mà ở phía máy chủ Python: hồ sơ cProfile 300 lượt gọi cho thấy ~40% thời gian là `copy.deepcopy` trong `blocks._expr` (sao chép cây cú pháp rồi viết lại mã mỗi lần gọi). `_expr` là hàm thuần của ba chuỗi, nên đã thêm `lru_cache`; kết quả giống hệt. Chuỗi 1 triệu dòng: ~0,55–0,65 ms → ~0,35 ms mỗi lần; từ 1 nghìn đến 4 triệu dòng còn 0,26–0,36 ms (cùng máy, số giữa của 31 lần đo). Lệnh: `.venv-duel/Scripts/python bench/chain_card.py`.
- **Lưu đệm dựng mã kernel (2026-12-15):** bảy hàm dựng mã (`_reduce_source`, `_fold_source`, `_chunk_total_source`, `_chunk_scan_source`, `_map_source`, `_keep_source`, `_place_source`) cũng là hàm thuần của `Flow` (bất biến, băm được) nên thêm `lru_cache`; mã sinh ra y hệt. Chuỗi 1 triệu dòng, 5 lần chạy mỗi bên cùng máy (500 lượt/lần): không đệm 0,31–0,40 ms (giữa 0,34), có đệm 0,26–0,30 ms (giữa 0,27), tức bớt ~0,07 ms. Số lời gọi hàm Python mỗi 300 lượt giảm 367 nghìn → 281 nghìn. Kiểm thử `test_blocks`, `test_streaming`, `test_column_cache`, `test_columns` (65 bài) qua.
- Giới hạn: chưa đo chuỗi từ 3 bước trở lên trong thư viện. Phần còn lại (~0,25 ms) chủ yếu là ba lượt chạy card (nạp, chạy, đồng bộ); muốn thấp hơn phải gộp lượt chạy hoặc dùng đồ thị lệnh của card, chưa làm.
