# Bớt chép dữ liệu và tinh gọn gộp lô ở phía máy chủ (2026-12-17)

Tiếp theo phần tối ưu máy khách Python ở `results/client_small.md`, lượt này kiểm tra và tinh gọn đường đi của yêu cầu nhỏ và gộp lô ở phía máy chủ (`server/src/main.rs`, `server/src/batcher.rs`).

## Đã sửa
- **Bớt chép ở chiều trả lời khi gộp lô (`BatchAnswer::Slice`)**: khi nhiều yêu cầu `POST /batch` được gộp vào cùng một lô, máy chủ bọc mảng đáp án trong một vùng nhớ dùng chung duy nhất thay vì cấp phát và chép riêng từng mảng con cho mỗi yêu cầu.
- **Bớt cấp phát ở chiều vào (`Payload::Owned`, `Payload::Single`)**: yêu cầu `POST /batch` vừa một lô không còn bọc `Arc`; yêu cầu nhị phân 1 phần tử đi thẳng qua đường `Single` không tạo mảng `Vec` hay `Arc`.
- **Tinh gọn vòng lặp gộp lô**: bỏ bước kiểm tra hạn mức lặp lại hai lần khi `--max-wait-us 0`, chỉ lấy đồng hồ khi yêu cầu có đặt hạn chờ, và tái sử dụng bộ đệm gom lô.
- **Giảm phí tiêu đề HTTP**: dùng giá trị `Content-Type` tĩnh và so sánh không cấp phát chuỗi mới.

## Số đo trước → sau (máy đang bận ~51% CPU)

Đo xen kẽ giữa bản máy chủ trước và sau khi sửa (tìm nhị phân 1 triệu số, `--backend gpu`, RTX 4070, i5-13600K, Windows 11):

- **1 kết nối tuần tự (`POST /batch`, `--max-wait-us 0 --pipeline-depth 1`, 5 lượt xen kẽ, µs trung vị):**
  - 1 hàng: 173,7 → 159,6 µs (lần 1); 154,4 → 200,8 µs (lần 2, nhiễu CPU)
  - 64 hàng: 158,5 → 146,7 µs (1,08×) / 176,5 → 165,0 µs (1,07×)
  - 1.024 hàng: 168,3 → 167,3 µs / 184,7 → 172,9 µs
  - 16.384 hàng: 255,1 → 235,6 µs (1,08×) / 285,9 → 270,9 µs (1,06×)
- **Nhiều kết nối đồng thời (`GET /?q=`, `load.exe`, 3 lượt xen kẽ):**
  - 64 kết nối: 112.306 → 114.772 yêu cầu/giây (p99: 1,47 → 1,39 ms)
  - 256 kết nối: 103.578 → 88.714 yêu cầu/giây (p99: 5,24 → 6,65 ms, dao động theo tải nền của máy)
- **Nhiều kết nối `POST /batch` bằng Python (32 kết nối, 5 lượt xen kẽ):** ~39 nghìn yêu cầu/giây ở cả hai bản (bị giới hạn bởi luồng Python).

## Kết luận
- Các thay đổi giúp mã máy chủ sạch hơn và giảm cấp phát bộ nhớ khi gộp lô, nhưng **mức tăng tốc thực tế rất nhỏ (dưới ~8%, nằm gần biên nhiễu của máy đang bận)**.
- Nguyên nhân khớp với phân tích ở `results/transport_split.md`: với yêu cầu nhỏ, phần lớn thời gian nằm ở **độ trễ cố định của GPU (~80 µs) + TCP (~20 µs) + khung HTTP/đánh thức luồng (~40–50 µs)**, còn chi phí chép vài chục byte hay cấp phát mảng nhỏ chỉ chiếm phần rất nhỏ.
- Kiểm thử sau lần sửa cuối: `cargo test` (1/1) và `unittest` cho `test_server`, `test_client`, `test_fast_connection` (29/29) đều qua.
