# SynBit so với C++: kết quả đo

Máy đo: card RTX 4070, bộ xử lý 20 luồng. Đơn vị là mili giây, càng nhỏ càng nhanh.
Cột "C++" là cách chạy nhanh nhất trên bộ xử lý (đã dùng cả 20 luồng).
Số trong ngoặc là nhanh gấp mấy lần C++.

| Bài toán | C++ | Viết tay cho card NVIDIA | SynBit, đường NVIDIA | SynBit, đường Vulkan (nhiều hãng card) |
|---|---:|---:|---:|---:|
| Vẽ hình fractal Mandelbrot | 17,3 | 0,8 đến 19 (không ổn định) | 1,1 (15 lần) | 1,6 (11 lần) |
| Tìm một số trong 67 triệu số | 13,1 | 0,89 (15 lần) | 0,91 (14 lần) | 0,72 (18 lần) |
| 4 triệu lượt tìm trong 16 triệu số đã sắp xếp | 318 | 6,0 (53 lần) | 4,3 (75 lần) | 4,8 (66 lần) |
| Sắp xếp 16 triệu số | 55 | 40 (1,4 lần) | 50 (1,1 lần) | 40 (1,4 lần) |
| Bài khó: đếm mọi cách xếp 15 quân hậu | 73 | 40 (1,8 lần) | 54 (1,4 lần) | 50 (1,5 lần) |

Mọi cách chạy đều ra đúng cùng một kết quả.

## Cần hiểu đúng các con số

- Bảng chỉ tính thời gian tính toán, khi dữ liệu đã nằm sẵn trên card. Chép dữ liệu
  sang card và về mất thêm: khoảng 38 ms cho bài tìm một số, 24 ms cho bài sắp xếp,
  16 ms cho bài tìm nhiều lượt. Nếu chỉ chạy một lần rồi thôi thì sắp xếp và tìm
  một số trên card **không nhanh hơn** C++.
- Card lợi nhất khi có rất nhiều phép tính giống nhau, độc lập (tìm nhiều lượt, fractal).
- Bài xếp hậu khó vì mỗi nhánh tìm dài ngắn khác nhau, card phải chờ nhau.
- Số của SynBit và bản viết tay là số ở giữa của ba lần đo. Số C++ lấy từ lần đo
  trước, lúc máy rảnh: ba lần đo mới, C++ chậm hơn 1,5 đến 3 lần do máy đang bận,
  nên dùng số cũ để không làm SynBit trông đẹp hơn thực tế.

## Sau lần sửa mới nhất

- Đường Vulkan: bài xếp hậu nhanh hơn khoảng 9 lần (445 xuống 50), vẽ fractal
  nhanh hơn khoảng 3 lần. Tìm kiếm và sắp xếp không đổi.
- Gọn mã trên đường NVIDIA: chỉ lợi vài phần trăm, gần như không đo được. Phần
  còn lại là các kiểm tra an toàn bắt buộc (chống tràn dữ liệu, chống lặp vô tận).
- Đã sửa một lỗi hiếm: với chương trình bị hỏng theo kiểu đặc biệt, card NVIDIA
  có thể báo lỗi sai. Chương trình bình thường không bị.
- Chỉ mới đo trên card NVIDIA, chưa thử card AMD hay Intel.

[Số đo chi tiết](report.md)
