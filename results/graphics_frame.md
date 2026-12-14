# Một khung hình 3D nhiều hiệu ứng trên SynBit

Các số dưới đây được đo trước khi tăng tốc phép chia Vulkan. [Xem phép đo mới ở 1080p](rust/vulkan_frame.md).

Card: NVIDIA GeForce RTX 4070; đang bận 4% trước khi đo (dùng chung với việc khác). CUDA lấy trung vị 15 lần, Vulkan 5 lần.
Chạy lại: `.venv/Scripts/python.exe -m bench.graphics_frame`.

Thời gian (ms). Muốn đạt 60 khung/giây thì cả khung phải dưới 16,7 ms.

| Phần | 320x180 | 1280x720 | 1920x1080 |
|---|---|---|---|
| bins | 0.067 | 0.063 | 0.082 |
| geometry | 0.278 | 1.101 | 2.123 |
| shadow | 0.167 | 0.635 | 1.028 |
| occlusion | 0.062 | 0.189 | 0.388 |
| reflection | 0.303 | 0.995 | 1.906 |
| compose | 0.024 | 0.036 | 0.169 |
| cả khung, lần lượt | 0.742 | 2.980 | 6.268 |
| cả khung, ba phần giữa chạy song song | 0.642 | 2.848 | 5.881 |
| cả khung, Vulkan (lần lượt) | 3.236 | 20.278 | 46.888 |

## Thêm vật thể, 1920x1080

| Số quả cầu | hỏi mọi quả (ms) | chỉ hỏi quả trong ô (ms) | điểm ảnh khác nhau |
|---|---|---|---|
| 3 | 10.28 | 10.12 | 0 |
| 12 | 14.14 | 12.29 | 0 |
| 48 | 42.52 | 27.21 | 0 |
| 192 | 134.90 | 54.12 | 0 |

Ảnh: [graphics_frame.png](graphics_frame.png).
