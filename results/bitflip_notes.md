# Lật bit có kiểm soát (2026-12-13)

Mã: `bench/bitflip_bench.py 2000 12345` -> `results/bitflip.json` và `results/bitflip.md` (bảng). Seed 12345, 2000 lần mỗi ô, xoay vòng 7 chương trình (mandelbrot, scan, lookup, histogram, prefix, scatter, nqueens). Python 3.14.5, NumPy 2.5.5, CPU, chạy khoảng 6 giây, dùng bộ giải mã Python tham chiếu. "Đúng nguyên" nghĩa là các từ lệnh giải ra trùng bản gốc. Mốc so sánh: cùng từ lệnh lưu thẳng kèm CRC32 (không sửa lỗi), lật cùng số bit.

- Lật k bit ngẫu nhiên trên ảnh (đúng nguyên): k=1 100%; k=2 98,05%; k=3 95,5%; k=5 85,4%; k=10 51,15%. Phần còn lại đều được báo lỗi, không lần nào bị đổi thầm lặng.
- Lật cả ô vuông: 2×2, 4×4, 8×8 đúng nguyên 100% (nhờ xếp lệch hàng/cột); 9×9 và 12×12 không phục hồi nhưng 100% được báo lỗi.
- Tỉ lệ lỗi độc lập 1e-4 / 1e-3 / 1e-2: Synbit đúng nguyên 99,95 / 94,7 / 1,6%. Mốc lưu thẳng 81,7 / 23,85 / 0%, phần còn lại chỉ biết "hỏng", không phục hồi. Số 94,7% khớp 94,6% của `bench/image_noise.py` (khác seed, khác tập chương trình).
- Sai thầm lặng: 0 trên 26.000 lần thử Synbit (và 0 ở mốc). Chỉ cho cận trên khoảng 1e-4 (tin cậy 95%), không chứng minh bằng 0. Về lý thuyết 3 bit trở lên trong một từ có thể lọt SECDED, khi đó CRC32 bắt (xác suất lọt khoảng 2^-32).
- Cái giá: ảnh 39×64 = 2496 bit cho 59 từ (1888 bit), tức thêm khoảng 32% dung lượng; chương trình nhỏ còn bị đệm lên bội của 64 từ.
- Giới hạn: chỉ là nhiễu bit giả lập, chưa phải lỗi thật của đĩa, mạng hay bộ nhớ. Chưa có tình huống thật chứng minh cần tính năng này (xem docs/DOI_THU.md).
