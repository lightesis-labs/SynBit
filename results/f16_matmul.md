# Nhân ma trận f16 → f32 bằng tensor core (2026-12-16) — lựa chọn bật khi chạy

Mã: `synbit/f16_matmul.py`; đo: `bench/f16_matmul_bench.py`; kiểm thử: `tests/test_f16_matmul.py` (9 bài đạt). Giải thích: [docs/INT8_MATMUL.md](../docs/INT8_MATMUL.md).

**Vì sao là lựa chọn, không phải mặc định.** Tích f16×f16 tính đúng trong f32, nhưng tensor core cộng theo thứ tự và độ chính xác riêng của phần cứng nên từng giá trị có thể lệch vài đơn vị cuối so với NumPy/CPU. Theo quy tắc dự án (tăng tốc đổi kết quả chỉ là lựa chọn lúc chạy), hàm `matmul_f16` phải được gọi rõ; không có card sm_80+ thì báo lỗi chứ không âm thầm chuyển sang CPU. Cùng card, cùng cỡ, cùng dữ liệu: lặp lại giống từng bit (có kiểm thử). Số nguyên nhỏ (tổng < 2^24): khớp NumPy từng bit (có kiểm thử, kể cả cạnh lẻ).

**Phương pháp.** RTX 4070 (sm_89), driver 610.88, NumPy 2.5; hạt giống 2026; dữ liệu N(0,1) làm tròn f16; trung vị 15 lần; card dùng chung nên số dao động. Sai lệch so với tổng float64 của cùng đầu vào f16. Lệnh: `PYTHONPATH=. python bench/f16_matmul_bench.py 15`.

| Cạnh | f16 trọn gói (ms) | f16 chỉ nhân (ms) | NumPy f32 BLAS (ms) | sai lệch tối đa | tối đa / cận lý thuyết | sai lệch của f32 BLAS |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 0,90 | 0,022 | 0,21 | 6,1e-5 | 0,013 | 3,8e-5 |
| 512 | 2,08 | 0,035 | 0,96 | 1,8e-4 | 0,008 | 5,3e-5 |
| 1024 | 5,65 | 0,083 | 5,52 | 4,1e-4 | 0,005 | 7,6e-5 |
| 2048 | 16,68 | 0,482 | 37,66 | 1,2e-3 | 0,004 | 1,2e-4 |
| 4096 | 62,04 | 3,00 | 518 | – | – | – |

- Cận lý thuyết = K · 2^-23 · Σ|tích|. Sai lệch thực tế chỉ ≤ 1,3% cận.
- **Kết quả đáng lưu ý:** sai lệch tối đa của tensor core lớn hơn f32 BLAS khoảng 1,6–10 lần (cạnh 2048: 1,2e-3 so 1,2e-4), nhiều khả năng vì tensor core cộng tích lũy không làm tròn đúng chuẩn (suy đoán, chưa kiểm). Dùng được khi huấn luyện/suy luận chịu sai số cỡ f16; không dùng khi cần giá trị tham chiếu.
- 4096² chỉ nhân 3,0 ms ≈ 46 nghìn tỉ phép/giây (dòng GeForce chạy f16 cộng f32 chậm hơn nửa so với cộng f16 theo thông số công bố; chưa đo riêng).
- Trọn gói chậm hơn NumPy f32 BLAS ở cạnh ≤ 512 và ngang ở 1024 (chi phí tải lên/xuống), nhanh hơn ở ≥ 2048 (2,3× ở 2048, 8,4× ở 4096).
- Chưa làm: bf16, cộng f16 (tốc độ gấp đôi), so với cuBLAS, card khác.
