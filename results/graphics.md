# Đo đồ hoạ và mô phỏng bằng SynBit

Card: NVIDIA GeForce RTX 4070. Lấy trung vị 15 lần (Vulkan: 5 lần).
Chạy lại: `.venv/Scripts/python.exe -m bench.graphics_bench`.

## Vẽ cảnh 3D từ công thức, 1280x720

| Cách chạy | ms mỗi khung hình |
|---|---|
| synbit_cuda | 1.45 |
| synbit_vulkan | 14.42 |
| cuda_cpp_newton | 0.73 |
| cuda_cpp_sqrtf | 0.24 |

Chương trình: 58 dòng, 215 lệnh, 47/64 thanh ghi.
Số điểm ảnh khác bản SynBit: {'cuda_cpp_newton': 0, 'cuda_cpp_sqrtf': 2}.
Ảnh: [graphics_sdf.png](graphics_sdf.png).

## Sóng 2D, lưới 1024x1024, 500 bước

| Cách chạy | ms mỗi bước |
|---|---|
| synbit_cuda | 0.0639 |
| cuda_cpp | 0.0273 |
| synbit_vulkan | 0.0151 |
