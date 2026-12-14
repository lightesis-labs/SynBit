# Chọn k lớn nhất trên card (2026-12-13)

- **Nguyên lý.** `synbit/selection.py::_top_k_card`: đổi mỗi phần tử thành khoá u32 (khoá nhỏ = giá trị lớn; NaN khoá 0 để đứng đầu như CPU), 4 lượt đếm chữ số 8 bit (mỗi luồng một khối, không nguyên tử) tìm khoá ngưỡng, rồi gom phần tử có khoá <= ngưỡng (đếm theo khối, quét, ghi đúng thứ tự) và CPU chọn lại k trong tập nhỏ đó. Chỉ đọc mảng, không ghi cả mảng như sắp xếp.
- **Cách đo.** `python bench/topk_bench.py gpu` -> `results/topk.json`; RTX 4070 (CUDA), trung vị 7 lượt, uint32 ngẫu nhiên đã nằm trên card. Máy chạy nhiều phiên khác nên số NumPy dao động (k=100 ở 16,8 triệu: 21-55 ms).
- **Kết quả (16.777.216 số), ms.** k=1: NumPy 4,5 / top_k card 12,2 / sắp xếp cả mảng trên card 111. k=100: 54,8 / 12,6 / 207. k=10.000: 170 / 27,4 / 178. Với 1.048.576 số NumPy thắng mọi k (0,1-2,5 so với 3,7-4,7).
- **Kết quả âm.** Mảng nhỏ và k=1: NumPy nhanh hơn do mỗi lượt chạy tốn vài ms. Nhiều giá trị trùng đúng ở ngưỡng: tập gom có thể bằng cả mảng (đúng nhưng chậm). Vulkan chưa đo: tệp Vulkan đang lệch `blocks.py` (lỗi `unknown operation: begin`, cả `tables.sort` cũng lỗi) do phiên khác đang sửa `rust/src/vulkan.rs`.
- **Kiểm tra.** `tests/test_selection.py`: ref, cpu, gpu khớp từng bit với NumPy (uint32/int32/float32 có NaN, ±inf, -0.0, giá trị trùng).
