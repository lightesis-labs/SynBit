# Đặt tên mảng theo nội dung, và đo lại đường chép dữ liệu (2026-12-13)

Máy: i5-13600K, RTX 4070 (driver 610.88), Windows 11, Python 3.14.5, máy dùng chung (card bận 8–16% lúc đo).
Dữ liệu `uint32` ngẫu nhiên, seed 2026, trung vị 9 lần (đường `Session`: 3 lần). Đo bằng tệp tạm
(`time.perf_counter`), chỉ nên tin cỡ độ lớn.

## Đặt tên: `synbit/naming.py`

Trước: chép mảng rồi băm SHA-256 cả mảng trên một luồng. Mới: chia khúc cố định 1 MiB, mỗi luồng
chép và băm một khúc (cùng một lượt), tên là SHA-256 của kiểu dữ liệu và mã băm các khúc. Cùng nội
dung cho cùng tên, không phụ thuộc số luồng. Kiểm: `tests/test_naming.py` (3 bài).

| Cỡ mảng | Trước | Theo khúc |
|---|---|---|
| 4 KiB | 0,003 ms | 0,004 ms |
| 1 MiB | 0,82 ms | 0,75 ms |
| 4 MiB | 3,0 ms | 1,3 ms |
| 64 MiB | 53 ms | 18 ms |
| 256 MiB | 224 ms | 163 ms (một lượt đo, chưa rõ vì sao lợi ít hơn) |

**Trạng thái:** đã nối vào `Session._store` (`synbit/agent.py`). Gọi `Session.put` 64 MiB (phiên mới,
trung vị 9 lần) còn 12,5 ms. Đã chạy `tests.test_agent`, `test_array`, `test_ndarray`, `test_naming`,
`test_transfers`: 115 bài đạt; chưa chạy lại toàn bộ bộ kiểm tra.

## Kiểm lại kết quả và chép dữ liệu (đã được phiên khác sửa, đo lại)

- Gửi, chạy, đọc 16 triệu `i32` qua `Session` trên CUDA: kiểm lại bật 451–465 ms (trước 21.074 ms,
  vì lõi Rust nay nhận mảng bằng con trỏ thay vì JSON), tắt 101–112 ms.
- Tải 64 MiB về (vùng ghim dùng lại trong `synbit/cuda.py`): 6 ms (trước 34–36 ms).
- Gửi lên 64 MiB: bộ nhớ thường 12,9 ms; dữ liệu đã nằm sẵn trong vùng ghim 5,4 ms.
- Kết quả âm: chép sang vùng ghim rồi mới gửi mất 14,7 ms, không lợi hơn gửi thẳng. Muốn được
  5 ms thì bản giữ của phiên phải nằm sẵn trong vùng ghim; chưa làm.
