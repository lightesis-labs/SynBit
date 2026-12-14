# Vulkan tính khung hình 1080p nhanh gấp 2,37 lần

Ngày 13/12/2026, cùng cảnh ba quả cầu ở 1920 × 1080, thời gian tính một khung giảm từ **37,21 xuống 15,73 ms**. Ảnh và cả chín vùng dữ liệu trùng từng byte với bản cũ và CUDA. Đây là thời gian tính sáu phần của cảnh, chưa bao gồm việc chuyển ảnh về máy, hiển thị hoặc chạy trong trình duyệt.

## So sánh xen kẽ

| Bản đo | Trung vị từng đợt (ms) | Trung vị (ms) | Riêng card (ms) | Mốc 95% (ms) |
|---|---|---:|---:|---:|
| Gốc, chia 26 bước bằng số nguyên | 37,21 / 37,39 / 36,82 | 37,21 | 37,04 | 38,51 |
| Bản mới tắt chia nhanh | 37,27 / 37,04 / 36,95 | 37,04 | 36,88 | 37,97 |
| Thử ước lượng rồi chia thêm 5 bước | 24,60 / 24,12 / 25,38 | 24,60 | 24,47 | 26,13 |
| **Bản mới tự chọn theo card** | **15,73 / 15,78 / 14,68** | **15,73** | **15,62** | **15,94** |

RTX 4070 dùng được phép chia mới. So sánh trực tiếp trên card không qua phép thử với số cực nhỏ, nên cả bốn dòng đều so sánh bằng mẫu bit. Mức tăng ở đây đến từ phép chia. Chưa có số đo cho card bật được cả hai tối ưu.

Mỗi đợt bỏ ba khung đầu, lấy 21 khung tiếp theo. Ba cột cuối là trung vị của ba đợt cho từng chỉ số. Mốc 95% cho biết thời gian mà 95% số khung trong một đợt không vượt quá. Thời gian chính đo từ lúc gửi việc đến khi card báo xong, không tính khởi tạo, dịch mã, kiểm tra card hay sao chép dữ liệu. Thời gian riêng card lấy từ đồng hồ Vulkan. Thứ tự chạy theo số dòng trong bảng là 1–4–2–3, 4–1–3–2, 1–4–2–3.

Máy dùng chung nên thời gian dao động. Lần đo tách từng phần trước và sau cho 46,95 và 20,85 ms cả khung. Riêng hình học ước tính giảm từ 15,39 xuống 6,82 ms, lấy hiệu hai trung vị trên card khi thêm phần này. Một lần chạy lại bản dựng mặc định cho 17,61 ms. Vì thế chưa thể kết luận ứng dụng hiển thị ổn định 60 khung mỗi giây.

## Vì sao giữ được kết quả

```mermaid
flowchart TD
    A["Mở card lần đầu"] --> B["Thử riêng phép chia và so sánh"]
    B --> C["Lưu lựa chọn theo card"]
    C --> D{"Chia nhanh đạt và số nằm trong miền chuẩn?"}
    D -->|Có| E["Ước lượng thương và sửa bằng phần dư"]
    D -->|Không| F["Chia bằng số nguyên"]
    C --> G{"So sánh trực tiếp đạt?"}
    G -->|Có| H["So sánh trực tiếp"]
    G -->|Không| I["So sánh mẫu bit"]
```

Mỗi phép thử dùng 24 × 24 cặp, gồm cả hai dấu của 0, số rất nhỏ, vô cực và NaN. Nếu card không cam kết giữ số cực nhỏ, phép thử bắt buộc cho cộng, trừ, nhân vẫn phải đạt. Tách hai nhóm vì mỗi chương trình chỉ cho phép tám mảng. Mỗi thiết bị dùng chung giữ kết quả riêng. Phiên đã dịch mã giữ nguyên lựa chọn đó. Nếu mất thiết bị, SynBit thử lại trên thiết bị mới.

Với số chuẩn hữu hạn và thương có số mũ chuẩn, SynBit đưa hai phần định trị về hai số nguyên A, B sao cho 1 ≤ A/B < 2. Card ước lượng Q = A × 2²³ / B. Sau khi chặn kết quả trong [1, 2] trước khi đổi thang, ước lượng q cách Q tối đa 2,5 đơn vị theo giới hạn của phép chia Vulkan. Tính r = A × 2²³ − qB. Dù hai tích lớn, hiệu lấy trên 32 bit vẫn chính xác vì |2r| ≤ 5B < 2²⁷.

So |2r| với B và 3B cho biết cần sửa 0, 1 hoặc 2 đơn vị theo dấu phần dư. Trường hợp đúng giữa hai số không thể xảy ra vì khi đó A × 2²⁴ phải bằng một số lẻ nhân B, trong khi 0 < B < 2²⁴. Các trường hợp còn lại, kể cả tràn, số rất nhỏ, số 0 và NaN, dùng phép chia cũ. Cách này giữ nguyên phép tính căn lặp tám lần của cảnh và lệnh căn bậc hai riêng của SynBit.

## Chạy lại

Windows 11 bản 26300, RTX 4070, trình điều khiển 610.88, Rust 1.100.1 GNU tối ưu release, Python 3.14.5, NumPy 2.5.5. Cảnh cố định trong `bench/graphics_frame.py`, không dùng số ngẫu nhiên. Chạy từ thư mục dự án trong PowerShell.

```powershell
.venv/Scripts/python.exe -m synbit.rust_core build
.venv/Scripts/python.exe -c "from synbit import rust_core as r; print(r.vulkan_resident('features', device=0))"
.venv/Scripts/python.exe -m bench.vulkan_passes --frame
.venv/Scripts/python.exe -m bench.vulkan_passes
$env:SYNBIT_VULKAN_NO_FAST_DIV = '1'
.venv/Scripts/python.exe -m bench.vulkan_passes --frame
Remove-Item Env:SYNBIT_VULKAN_NO_FAST_DIV
```

Biến `SYNBIT_VULKAN_NO_NATIVE_COMPARE` tắt so sánh trực tiếp tương tự. Chỉ cần biến tồn tại khi mở card lần đầu. Dùng tiến trình mới cho mỗi lựa chọn. Hai bản gốc và thử năm bước được đo qua `SYNBIT_CORE_LIBRARY` trỏ tới bản dựng riêng. Bản phát hành chỉ giữ cách nhanh nhất và cách cũ dự phòng.

Mã SHA-256 của ảnh là `bc3f94fa0c1db46085f063281fde57c656961b003a585bbc8164648a2cd4f3fb`. Ghép chín vùng theo thứ tự trong `bench/graphics_frame.py` cho `d8b9d9b951f9fdfebc81f484c1afe34feb80465879186938ec54acf382fa4a49`.

Kiểm tra ở `tests/test_vulkan_features.py` đối chiếu với Python trong cả phiên giữ lại và phiên đo giờ. `tests/test_graphics_frame.py` so từng phần ở 32 × 18. `tests/test_rust_core.py` và `tests/test_core_upgrade.py` kiểm tra mẫu bit ngẫu nhiên, lỗi chạy, ảnh mã lệnh hỏng và căn bậc hai. `tests/test_multi.py` dùng nhiều phiên trên cùng một card. Chưa đo hai card vật lý khác nhau.
