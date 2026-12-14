# Đóng góp cho SynBit

Cảm ơn bạn đã quan tâm. Dự án chạy theo vài quy tắc để kết quả luôn kiểm chứng được.

## Quy tắc cốt lõi

1. **Không phá định dạng cũ.** Định dạng chương trình v2 và số thứ tự mã lệnh phải chạy được như trước. Muốn đổi định dạng thì làm thành một phiên bản mới có bước chuyển đổi rõ ràng (ví dụ v3 cho lệnh nguyên tử).
2. **Python là bản đối chiếu độc lập.** Mọi kết quả của Rust, CUDA và Vulkan phải trùng từng bit với bản Python, kể cả khi có lỗi (tràn mảng, hết ngân sách vòng lặp) hoặc tệp chương trình bị hỏng. Không sửa bản Python chỉ để cho khớp.
3. **Mọi con số phải có cách tái lập.** Số đo mới ghi vào `results/` kèm lệnh chạy, hạt giống, card, driver, phiên bản phần mềm. Kết quả xấu hoặc âm cũng ghi lại.
4. **Không viết cứng thứ thuộc về người dùng/máy** (đường dẫn, tên, ngưỡng). Lấy từ đầu vào, cấu hình hoặc tự đo.

## Chạy kiểm thử

```powershell
.venv/Scripts/python.exe -m synbit.rust_core build
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

Một số kiểm thử cần card NVIDIA (CUDA) hoặc driver Vulkan 1.2; thiếu thì các kiểm thử đó không chạy được.

## Gửi thay đổi

- Mỗi thay đổi nhỏ, tập trung một việc, có kiểm thử đi kèm.
- Nếu thay đổi ảnh hưởng tốc độ, đo xen kẽ bản cũ và bản mới trong cùng một phiên (máy bận làm số dao động 1,5–3 lần).
- Cập nhật tài liệu liên quan ở `docs/` hoặc `results/`.

Bằng việc gửi mã, bạn đồng ý đóng góp theo giấy phép MIT của dự án.
