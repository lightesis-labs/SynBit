# Thói quen Python mà SynBit nhận (2026-12-13)

Các chỗ dưới đây được sửa vì mô hình AI hay viết như vậy và bị trình biên dịch từ chối
(số liệu: [results/llm_compare.md](../results/llm_compare.md)). Cả hai trình biên dịch (Python và Rust)
cho ra cùng một chương trình. Không thêm mã lệnh, định dạng chương trình không đổi.

| Cách viết | Cách xử lý |
|---|---|
| `x >> (2 * i)` với `x` là `u32`, `i` là `i32` | Số bước dịch được là số nguyên kiểu bất kỳ; kết quả theo kiểu của giá trị bị dịch (`i32`: `SAR`, `u32`: `SHR`). Số thực vẫn bị từ chối. |
| `x: u32 = 0` | Nhận chú thích `i32`, `u32`, `f32`. Số viết trần lấy kiểu đó; giá trị đã có kiểu khác thì báo lỗi, không đổi ngầm. |
| `a if c else b` | Chỉ nhánh được chọn mới chạy (dịch ra `JZ`/`JMP`). Hai nhánh cùng kiểu; số viết trần lấy kiểu của nhánh kia. |
| `~x` | Viết lại thành `x ^ -1`. |
| `x, y = y, x % y`, `a[i], a[j] = a[j], a[i]` | Gán nhiều đích một dòng, vế phải cùng số phần tử, đích là tên hoặc phần tử mảng. Vế phải được tính xong trước khi ghi (như Python); chỉ phần tử nào đọc thứ đã bị ghi ở đích đứng trước mới cần biến tạm, nên `a, b = 0, 1` vẫn cho số viết trần lấy kiểu của `a`, `b`. Viết lại ở bước chung nên không thêm mã lệnh. Vế phải không phải bộ giá trị cùng độ dài (`p, q = a[t]`, `p, *q = ...`) bị từ chối kèm lý do. |
| Hàm phụ nhận `t: index` | Được; kernel là hàm `index` không bị hàm khác gọi. |
| `[0] * 9`, `[i for i in ...]` | Vẫn không hỗ trợ (mỗi luồng chỉ có thanh ghi), nhưng báo rõ lý do và cách thay thế. |

## Cố ý không đổi

- Biến mới gán số nguyên trần vẫn là `i32`. Đổi mặc định hoặc suy kiểu ngược từ chỗ dùng sẽ làm đổi nghĩa
  chương trình đang chạy được. Thông báo lỗi `type mismatch i32 / u32` nay chỉ cách viết `x: u32 = 0`.
- Không có mảng riêng cho từng luồng: cần mã lệnh mới và phải nâng phiên bản định dạng chương trình.

## Cách kiểm tra

- `python -m unittest tests.test_python_habits`: hai trình biên dịch cho cùng chương trình; CPU, CUDA,
  Vulkan cho cùng kết quả; các lỗi được báo đúng.
- So với bản trước khi sửa trên 897 đoạn mã nguồn lấy từ kho (câu trả lời đã lưu, bài kiểm tra, ví dụ):
  418 đoạn trước đây dịch được cho ra chương trình y hệt (mã lệnh, hằng, số thanh ghi); 53 đoạn trước bị từ
  chối nay dịch được; không đoạn nào mất.

## Điểm lệch có từ trước (chưa sửa)

Trình biên dịch Python bỏ qua `i32(x, ignored=1)` và tham số `*args`, còn Rust từ chối. Hai trường hợp này
có sẵn trong bài kiểm tra cho Rust và không liên quan đến thay đổi trên.
