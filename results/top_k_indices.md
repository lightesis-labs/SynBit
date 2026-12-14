# Chọn k vị trí lớn nhất trên card (`top_k_indices`, 2026-12-14)

(Chưa chép vào docs/PAPER_NOTES.md vì tệp đó đang do phiên khác giữ; cần chép sang khi họ nhả.)

- Mã: `synbit/selection.py` (`top_k_indices`); kiểm thử `tests/test_top_k_indices.py` (so với bản sắp xếp Python độc lập; có NaN, -0.0, nhiều giá trị trùng ngưỡng; CPU/ref/CUDA khớp từng chỉ số).
- Cách làm: dùng lại radix select của `top_k`, gom thêm vị trí gốc. Card chỉ chép về tập ứng viên nhỏ (~k phần tử cộng các giá trị trùng ngưỡng), không chép cả mảng điểm. Quy ước: giá trị lớn trước, bằng nhau thì vị trí nhỏ trước.
- Đo (RTX 4070, int32, k=10, trung vị 5 lần, tính cả chép từ NumPy lên card, máy dùng chung nên nhiễu):

| Số phần tử | CUDA | Vulkan | CPU (NumPy) |
|---|---|---|---|
| 16,8 triệu | 27,8 ms | 112,7 ms | 132 ms |
| 33,5 triệu | 46,2 ms | 89,2 ms | 340 ms |

- Dưới ngưỡng đo theo máy (`python -m synbit.calibrate`) hàm tự ở lại CPU.
- Gotcha: bản CPU đầu xếp cả mảng bằng `lexsort`, mất ~3 giây ở 16,8 triệu; sửa bằng `np.partition` rồi chỉ xếp tập khoá <= khoá thứ k (còn 132 ms).
- Tái lập: `PYTHONPATH=. python` rồi gọi `top_k_indices(a, 10, backend="gpu")` trên mảng `int32` ngẫu nhiên.

## Kết quả âm tính: ở 1 triệu phần tử không đáng nối vào thí nghiệm nén 8 bit

- 1.048.576 điểm int32, k=10, ép chạy trên card (ngưỡng = 0), tính cả chép từ NumPy lên: CUDA 7,0 ms, Vulkan 5,6 ms; CPU 7,5 ms. Nghĩa là chi phí cố định mỗi lần gọi (4 lượt đếm + gom) lấn át; thí nghiệm `experiments/quant_1m/speed.py` hiện lấy top-k cả bước trong ~3–5 ms mỗi truy vấn nên thay vào không nhanh hơn, không đổi.
- Hàm chỉ có lợi từ khoảng 16 triệu phần tử trở lên (bảng trên). Muốn lợi ở 1 triệu cần gom nhiều truy vấn vào một lượt chọn, chưa làm.

## Gộp nhiều truy vấn: `top_k_indices_rows` (2026-12-14)

- Mã: `synbit/selection.py`; kiểm thử `tests/test_top_k_indices.py` (từng hàng khớp từng chỉ số với `top_k_indices` trên ref/CPU/CUDA, có giá trị trùng, NaN, k=1 và k=n-1, hàng/cột rỗng, đầu vào sai).
- Cách làm: Q hàng dùng chung 4 lượt đếm và 1 lượt gom; mỗi hàng có tiền tố/ngưỡng riêng. Phí cố định mỗi lần gọi chia cho Q.
- Đo (RTX 4070, int32, k=10, trung vị 5 lần, tính cả chép từ NumPy lên; máy dùng chung nên nhiễu):

| Q × N | CUDA gộp | CUDA từng hàng | Vulkan gộp | Vulkan từng hàng | CPU từng hàng |
|---|---|---|---|---|---|
| 16 × 1 triệu | 23,8 ms | 82,7 ms | 45,9 ms | 90,5 ms | 109,6 ms |
| 64 × 262 nghìn | 33,3 ms | 357,5 ms | 114,3 ms | 1263 ms | 164,5 ms |
| 4 × 4,2 triệu | 46,9 ms | 86,2 ms | 74,3 ms | 104,6 ms | 310,2 ms |

- Nghĩa là ~1,5 ms/truy vấn ở 16 × 1 triệu (đảo ngược kết quả âm tính khi gọi từng hàng ở 1 triệu: 5–7 ms). Phần lớn thời gian còn lại là chép 64 MB điểm lên card; điểm đã ở trên card thì truyền `DeviceArray` (các hàng nối nhau) kèm `rows=Q`. Đo 2026-12-14 (RTX 4070, driver 610.88, 16 × 1 triệu int32, seed 1, k=10, trung vị 15 lần, hai lượt): đầu vào NumPy 20,9–21,7 ms, đầu vào trên card 8,8–9,2 ms (~0,57 ms/truy vấn).
- Ngưỡng "đủ lớn để gửi lên card" dùng tổng số phần tử (Q × N) với khoá `top_k:<backend>` đã đo theo máy; chưa đo riêng cho dạng gộp.
