# Đếm đủ khi nhiều luồng cùng ghi một ô

Với `c[0] += 1`, hai luồng có thể cùng đọc 10, cùng tính ra 11 rồi cùng ghi 11. Khi cần đếm đủ 12, dùng `atomic_add(c, 0, 1)`. Mỗi lượt cập nhật được thực hiện trọn vẹn. Chương trình cũ vẫn giữ nghĩa của `+=`.

```python
import numpy as np
from synbit import compile_source, run, races

src = """def count(i: index, c: u32s) -> None:
    atomic_add(c, 0, 1)
"""
p = compile_source(src)
c = np.zeros(1, np.uint32)
assert not races.check(p, 1024, arrays=[c])
run(p, 1024, arrays=[c], backend="gpu")
assert c[0] == 1024
```

## Chọn phép và giá trị ban đầu

| Câu lệnh | Tác dụng | Khởi tạo khi chưa có dữ liệu |
| --- | --- | --- |
| `atomic_add(a, i, v)` | Cộng vào ô i, giữ 32 bit thấp | 0 |
| `atomic_min(a, i, v)` | Giữ giá trị nhỏ hơn | Số lớn nhất của kiểu |
| `atomic_max(a, i, v)` | Giữ giá trị lớn hơn | Số nhỏ nhất của kiểu |

Ba lệnh chỉ dùng riêng từng dòng, nhận đúng ba đối số và không trả giá trị cũ. Chỉ số phải là số nguyên. Giá trị phải cùng kiểu với phần tử mảng. Ví dụ với mảng `u32s` và số thứ tự luồng `i`, dùng `atomic_max(a, 0, u32(i))`. Khi gọi từ Python, truyền mảng NumPy `uint32`. Với số có dấu, dùng `x.view(np.uint32)` trên mảng `int32` và khai báo tham số `i32s` trong chương trình. Kiểu khai báo quyết định cách so sánh.

**Để kết quả lặp lại được**, mỗi ô chỉ dùng một loại phép trong mỗi lần chạy. Đọc kết quả ở lần chạy kế tiếp. Cộng rồi lấy số nhỏ hơn có thể cho kết quả khác với làm theo thứ tự ngược lại. Phép cập nhật chỉ bảo vệ chính ô đích, kể cả khi đối số có biểu thức đọc mảng khác. Không hỗ trợ mảng số thực vì đổi thứ tự cộng có thể đổi cách làm tròn.

## Kiểm tra ghi đè khi cần

```python
unsafe = compile_source(src.replace("atomic_add(c, 0, 1)", "c[0] += 1"))
for r in races.check(unsafe, 1024, arrays=[c]):
    print(r.slot, r.index, r.first.thread, r.second.thread, r.first.pc, r.second.pc)
```

`synbit/races.py` chạy bản Python trên bản sao của các mảng, giữ nguyên đầu vào kể cả khi lỗi. Mỗi ô có vấn đề trả về một cặp truy cập của hai luồng khác nhau. Các số thứ tự mảng, ô, luồng và lệnh đều bắt đầu từ 0. Mỗi truy cập còn có tên lệnh và giá trị 32 bit đã đọc, đã ghi hoặc đưa vào phép cập nhật.

Công cụ báo khi hai luồng ghi thường khác giá trị, một luồng ghi và luồng khác đọc thường, hoặc trộn ghi thường với cập nhật an toàn. Hai phép an toàn không gây cảnh báo. Hai lần ghi thường cùng giá trị cũng được bỏ qua. Đây là kiểm tra trên dữ liệu và nhánh đã chạy, có thể bỏ sót nhánh khác. Chi phí bộ nhớ tăng theo số ô được chạm tới. Không tự bật khi chạy trên GPU.

## Tương thích và đối chiếu

- `synbit/isa.py` và `rust/src/lib.rs` giữ mã 0–41, thêm 42 cho cộng, 43 cho nhỏ nhất, 44 cho lớn nhất. Cách dùng ba trường giống `STORE`, lần lượt là thanh ghi giá trị, số thứ tự mảng và thanh ghi chỉ số.
- `synbit/progfile.py` và `rust/src/progfile.rs` đọc v2 và v3. Chỉ ghi v3 khi có lệnh mới. V2 chứa lệnh mới bị từ chối ngay cả khi tính lại đúng tổng kiểm tra. Cả hai phía từ chối giới hạn vòng lặp vượt 2³¹ − 1, vì bộ đếm trong trình thông dịch CUDA có dấu.
- `synbit/desugar.py` đã xử lý `min` và `max` lồng trong đối số. Hai trình biên dịch dùng chung bước này. `synbit/cpu_ref.py` tính kết quả riêng để đối chiếu Rust và GPU. Chỉ số ngoài mảng dừng luồng và báo lỗi như khi đọc hoặc ghi thường, kể cả khi chỉ một luồng vượt biên.
- `synbit/backends.py` truyền một bit dấu cho từng mảng vào trình thông dịch CUDA. `rust/src/ptx.rs` dùng phép gộp trực tiếp, `rust/src/spirv.rs` cập nhật trong phạm vi toàn thiết bị. Nhánh nhảy vào giữa vòng lặp vẫn dùng đường dịch CUDA tắt tối ưu và đường Vulkan dùng bảng nhảy. `synbit/agent.py` coi cả ba phép là ghi để lấy kết quả về, giữ nguyên bản đầu và kiểm tra đủ các luồng.

## Thử lại

Các đoạn dưới nói về "ảnh", `reader.py` và số bit sửa là kết quả lịch sử, đo trước khi cơ chế ảnh bị bỏ (13/12/2026). Hiện chương trình lưu thành byte kèm CRC32 và các bài thử dùng `bytes_from_words`.

Ngày 12/12/2026 trên Windows, RTX 4070, trình điều khiển 610.88, Python 3.14.5, NumPy 2.5.5 và Rust 1.100.1 GNU. Tại thư mục dự án, đặt `spirv-val` trong PATH nếu muốn kiểm thêm mã Vulkan. Bài kiểm tra tự gọi công cụ với `--target-env vulkan1.2` khi tìm thấy.

```powershell
./.venv/Scripts/python.exe -m synbit.rust_core build
./.venv/Scripts/python.exe -m unittest discover -s tests -p test_atomic.py -v
./.venv/Scripts/python.exe -m unittest discover -s tests
```

Bản dựng mặc định đã qua 104 bài kiểm tra, gồm 10 bài trong `tests/test_atomic.py`. Đã kiểm tra mã Vulkan bằng SPIRV-Tools v2026.6-dev.

Cho 65.536 luồng cùng tăng một ô từ 0. Trước khi sửa, hai bản CPU đếm đủ, cả năm đường GPU đều cho 1 trong lần đo đầu. Con số sai thay đổi theo lịch chạy nên bài thử kiểm tra khả năng phát hiện xung đột. Với phép cộng an toàn, cả bảy đường đều cho 65.536, gồm Python, Rust CPU, Rust CUDA độc lập, CUDA qua ba chế độ `rust`, `native`, `interp` và Vulkan.

Các mẫu cố định kiểm tra thêm số âm, tràn số, chỉ số khác nhau theo luồng, vượt biên, quá giới hạn vòng lặp và dữ liệu giữ trên card qua nhiều lần chạy. Đã so từng byte ảnh của 9 chương trình trong `kernels.ALL` trước và sau thay đổi, đồng thời so với `results/rust/*.sbit.png`. Không có sai khác. Ảnh v3 sửa được một bit sai trong mã lệnh và chạy đúng, từ chối hai bit sai trong cùng một từ hoặc tổng kiểm tra sai.

Thử kết hợp thêm với `synbit/reader.py` và `synbit/batch.py` bằng chương trình `MIXED` trong bài thử. Đảo điểm ảnh hàng 0 cột 4, đọc lại rồi chạy một lô với 1, 31, 32, 33, 64, 65, 255, 256, 257 và 8.193 luồng. Dùng `np.random.default_rng(42)` sinh đều 32 bit cho ba mảng dài lần lượt bằng số luồng, 5 và 4. Cả mười kết quả và mảng sau chạy khớp bản Python. Chưa thử trên card hãng khác.

Thử thêm hai nhóm ảnh v3 của `MIXED` với cùng một bộ sinh `random.Random(42)`, không đặt lại giữa hai nhóm. Python và Rust đồng ý cả 2.000 lần về việc nhận hay từ chối ảnh, nội dung đọc được và số bit sửa.

- Nhóm đầu gồm 1.000 lần. Mỗi lần chọn đều một từ bằng `randrange` trong phần đầu, hằng hoặc mã lệnh rồi chọn một trong 32 bit để đảo. Dùng `image_from_words` trong `tests/test_atomic.py` tính lại tổng kiểm tra và bit sửa lỗi. Có 431 chương trình hợp lệ và 569 bị từ chối. Đây là thử bộ kiểm tra cấu trúc. Chương trình hợp lệ sau sửa có thể mang nghĩa khác.
- Nhóm sau gồm 1.000 lần. Mỗi lần dùng `randrange(1, 41)` rồi `sample` để chọn các điểm ảnh khác nhau trên ảnh gốc theo thứ tự hàng. Có 238 ảnh đọc được đúng mã và hằng gốc, 762 ảnh bị từ chối.

Nguyên mẫu trong `bench/launch_latency.py` cũng lấy phần xử lý lệnh từ trình thông dịch CUDA. Thiếu thông tin dấu khiến nguyên mẫu không dịch được. Đã truyền `backends.signed_slots(p)` cho từng chương trình và chạy `python bench/launch_latency.py --programs 8` với `PYTHONPATH=.`. Kết quả qua đối chiếu nội bộ với trình thông dịch và CPU.
