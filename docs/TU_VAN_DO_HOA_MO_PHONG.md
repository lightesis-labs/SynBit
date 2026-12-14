# Synbit cho đồ hoạ, mô phỏng vật lý và 3D (2026-12-12)

> **Bản tư vấn ngày 12/12, giữ làm lịch sử.** Một số điều nêu là vướng mắc có thể đã được giải quyết sau đó; hiện trạng xem [TONG_QUAN_KY_THUAT.md](TONG_QUAN_KY_THUAT.md).

## Trả lời ngắn

Làm được, nhưng chưa cạnh tranh được nếu coi Synbit là ngôn ngữ đồ hoạ hay bộ
mô phỏng cho người viết tay. Cửa hợp lý hơn: **AI viết đoạn tính nhỏ, chạy an
toàn trên card, kết quả giống nhau giữa CPU, CUDA và Vulkan**.

## Đã đo (RTX 4070, driver 610.88)

Mã đo `bench/graphics_bench.py`, số liệu `results/graphics.md`.

| Việc | Synbit CUDA | Viết thẳng CUDA C++ | Synbit Vulkan |
|---|---|---|---|
| Vẽ 3 khối cầu hoà vào nhau, 1280x720 | 1,45 ms | 0,73 ms (cùng cách tính căn), 0,24 ms (căn có sẵn) | 14,4 ms |
| Sóng 2D 1024x1024, mỗi bước | 0,064 ms (trước khi sửa: 0,126) | 0,027 ms | 0,015 ms (gửi cả loạt bước một lần) |

- Ảnh: [graphics_sdf.png](../results/graphics_sdf.png).
- Ở cỡ nhỏ, bản Python đối chiếu, CPU Rust, CUDA và Vulkan cho cùng từng bit.
- Số dao động theo tải vì máy đang chạy việc khác.
- Chưa tìm nguyên nhân vì sao Vulkan vẽ chậm hơn CUDA khoảng 10 lần.

## Đã gỡ

- **Chi phí mỗi lần gọi.** Trước đây mỗi lần gửi bảng tham số, máy đứng chờ card
  làm xong việc trước đó. Nay xếp tham số vào hàng đợi (không chờ) và chỉ gửi
  phần đã đổi. Đo trong cùng một lượt chạy (sóng, đổi mảng mỗi bước, trung vị 5
  lần): 0,089 -> 0,034 ms/bước.
- **Giới hạn 64 ô nhớ tạm.** Khi chương trình không vừa, hai trình biên dịch cho
  các giá trị không sống cùng lúc dùng chung ô. Chương trình vốn đã vừa vẫn ra
  đúng mã như cũ; định dạng ảnh không đổi. Kernel vẽ giờ viết được `for`, `min`,
  `max` và còn 47/64. Test: `tests/test_registers.py`.
- **Còn lại.** Mỗi hằng số khác nhau vẫn giữ một ô từ đầu chương trình đến lần
  dùng cuối, và biến cần cùng lúc vẫn tối đa 64.

## Một khung hình nhiều hiệu ứng, chạy song song

Mã `bench/graphics_frame.py`, số liệu `results/graphics_frame.md`, ảnh
[graphics_frame.png](../results/graphics_frame.png), test `tests/test_graphics_frame.py`.

Khung chia 5 phần giống cách game chia khung: dựng hình (tìm bề mặt, hướng mặt),
bóng mềm, che sáng quanh góc khuất, phản chiếu, rồi trộn lại. Bóng, che sáng và
phản chiếu chỉ đọc kết quả dựng hình nên được gửi cùng lúc trên 3 hàng đợi riêng.

| Cỡ ảnh | Lần lượt | Ba phần giữa cùng lúc | Vulkan |
|---|---|---|---|
| 320x180 | 0,74 ms | 0,64 ms | 3,2 ms |
| 1280x720 | 2,98 ms | 2,85 ms | 20,3 ms |
| 1920x1080 | 6,27 ms | 5,88 ms | 46,9 ms |

- Full HD với 3 khối cầu: khoảng 160 khung/giây trên CUDA, đủ 60 khung/giây.
- Chạy cùng lúc lợi ít (vài phần trăm ở cỡ lớn): mỗi phần một mình đã làm card bận kín.
- Kết quả CUDA lần lượt, CUDA song song và Vulkan trùng từng điểm ảnh.
- Vulkan chậm hơn CUDA khoảng 4-8 lần ở cảnh này, chưa tìm ra nguyên nhân.

### Nhiều vật thể: chỉ hỏi những khối ở gần

Trước đây mỗi điểm ảnh, ở mỗi bước dò, tính khoảng cách tới **mọi** khối, mỗi
khối một lần lấy căn. Nay có hai cách lọc, viết bằng Synbit, không sửa ngôn ngữ:

1. Khối ở quá xa để đổi được hình thì bỏ qua trước khi lấy căn.
2. Chia không gian thành ô (64x32x64), mỗi khung ghi sẵn cho từng ô những khối
   có thể ảnh hưởng (chưa tới 0,1 ms). Ô quá đông (hơn 64 khối) thì hỏi hết.

Full HD, đo xen kẽ bản cũ và bản mới:

| Số khối | Bản cũ | Chỉ cách 1 | Cả hai cách |
|---|---|---|---|
| 3 | 11,1 ms | 13,3 ms | 10,4 ms |
| 12 | 27,5 ms | 16,5 ms | 16,7 ms |
| 48 | 115 ms | 45 ms | 29 ms |
| 192 | 473 ms | 139 ms | 59 ms |

- Ảnh mới trùng từng điểm với ảnh cũ, nhanh hơn 4 lần ở 48 khối, 8 lần ở 192 khối.
- 3 khối thì gần như không đổi; chênh lệch ở mức dao động của máy đang dùng chung.
- Từ 48 khối vẫn chưa đạt 60 khung/giây (cần dưới 16,7 ms).
- Việc nên làm tiếp: cho ngôn ngữ phép lấy căn dùng thẳng phần cứng. Hiện căn
  được tính bằng cách lặp 8 lần; ở bài vẽ phía trên, chỉ đổi riêng chỗ này trong
  CUDA C++ đã từ 0,72 xuống 0,24 ms.

## Vướng gì khi viết thật

| Thiếu | Hậu quả đã gặp |
|---|---|
| Tối đa 64 giá trị cần cùng lúc (đã bớt, xem "Đã gỡ") | Hằng số nhiều vẫn có thể làm chương trình bị từ chối |
| Không có căn, sin, cos, mũ | Tự lặp Newton, chậm thêm khoảng 3 lần so với căn có sẵn |
| Không có hàm con, kiểu vector | Phải chép lại đoạn tính cho x, y, z |
| Không có tam giác, ảnh mẫu (texture), đưa hình lên màn hình | Chưa dùng được cho đồ hoạ thời gian thực thông thường |
| Không tự tính đạo hàm | Không dùng được cho robot, học từ mô phỏng |

## Vẽ bằng công thức thay cho model 3D

- Hợp: khối cơ bản, hoà khối, cắt gọt, địa hình, hoa văn lặp, mô phỏng va chạm
  với hình đơn giản. Cảnh chỉ là vài con số nên rất nhẹ, AI sinh dễ.
- Không hợp: nhân vật, vật có hình tự do nhiều chi tiết, tài sản có sẵn từ
  Blender. Chi phí tăng theo số khối vì mỗi điểm ảnh hỏi mọi khối.
- Model 3D dạng tam giác: Synbit đọc được đỉnh và tam giác qua mảng, nhưng muốn
  nhanh cần cấu trúc tìm kiếm không gian hoặc phần cứng dò tia; Synbit chưa có cả hai.

## So với thị trường

| Công cụ | Mạnh ở | Synbit so với nó |
|---|---|---|
| [NVIDIA Warp](https://github.com/NVIDIA/warp) / [Newton](https://github.com/newton-physics/newton) | Mô phỏng, robot, có đạo hàm, nhiều bộ giải | Thua xa |
| [Slang](https://shader-slang.org/) (Khronos) | Viết đổ bóng, chạy nhiều nền, có đạo hàm | Thua xa |
| Taichi (chưa kiểm tra tình trạng 2026) | Viết Python, tính trên GPU | Thua về tính năng |

Điểm Synbit có mà phần so trên chưa thấy làm trọng tâm: chương trình được kiểm
tra trước khi chạy, lỗi vượt mảng và lặp vô hạn được báo, kết quả giống từng bit
giữa các nền, chương trình đóng gói thành ảnh chịu lỗi nhẹ. Đây là nhận định
từ tính năng, chưa phải đo so sánh.

## Nếu muốn đi hướng này, làm theo thứ tự

1. Thêm căn, sin, cos, mũ (cần định nghĩa chính xác từng bit và nâng phiên bản ảnh).
2. Cho phép hàm con.

Chưa làm tam giác, texture, dò tia phần cứng cho tới khi có người dùng cần.
