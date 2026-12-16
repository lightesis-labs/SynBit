# SynBit · Đặc tả kiểm chứng ISA

**SYNBIT-VERIFY-001 · D1 · Đã duyệt sau phản biện 9454d93**

Mốc mã nguồn [3976074f45b6c528d1c7706dbf6eedcb6dd60478](https://github.com/lightesis-labs/SynBit/tree/3976074f45b6c528d1c7706dbf6eedcb6dd60478). Các dòng dẫn tới mã và ghi chú cũ đều tính ở mốc này.

**O ·** Với cùng hai từ đầu vào `7fc12345` và `3f800000`, ba phép cộng, trừ, nhân f32 trả về **hai mẫu NaN khác nhau** trên các thiết bị đã thử. Cũng có khác biệt về loại lỗi và dữ liệu còn lại sau lỗi. **I ·** Chỉ riêng trường hợp NaN đã bác bỏ mệnh đề “mọi backend luôn trả kết quả giống từng bit” khi tính cả thiết bị đã thử. F-NAN là lỗi sinh mã SPIR-V.

[Phản ví dụ đã đo](#observations) · [Định dạng](#format) · [Số nguyên](#integers) · [Số thực](#floats) · [Bộ nhớ và điều khiển](#memory) · [Các đường khác](#extra)

## Hợp đồng sau phản biện

**O ·** Quyết định của người duyệt áp dụng cho mọi bảng dưới đây. Khi mã hoặc chú thích nêu rõ ý định, đó là hợp đồng. Sai khác với hợp đồng là lỗi. Các cột giả thuyết và kết quả đo D1 giữ vai trò bằng chứng.

| Quy tắc | O · Yêu cầu đã duyệt | I · Phân loại |
|---|---|---|
| F-NAN | Mọi kết quả NaN của FADD, FSUB, FMUL, FDIV phải là 0x7FFFFFFF. SQRT trả NaN phải là 0x7FC00000. Xem cpu.rs:250-255,410-414, cpu_ref.py:38-51, spirv.rs:465-467,583-585. | Lỗi sinh mã. float_op tại spirv.rs:323-329 trả bit trực tiếp, thiếu bước chọn hằng NaN như FDIV. |
| M1 | Với lưới dưới 2³⁰ luồng, chọn lỗi của luồng có chỉ số nhỏ nhất trong số các luồng gặp lỗi. Kiểm tra đủ loại, pc và chỉ số luồng. Không ngoại suy cho lưới lớn hơn. | Chọn theo mã lớn nhất hoặc thiếu thông tin vị trí đều sai. Ca M1 cần E1, pc=3, tid=0. |
| M2 | Mọi lỗi thực thi phải giữ nguyên từng bit của **tất cả** mảng phía máy chủ so với trước lần chạy. | Giữ lại dù chỉ một lần ghi thành công trước lỗi là vi phạm. |
| M6 | Nếu bất kỳ lệnh SPIR-V nào cần trên 65535 từ, bộ sinh mã phải trả lỗi và không phát mô-đun. | inst() tại spirv.rs:163-165 đóng gói độ dài vào 16 bit mà không kiểm tra tràn. |

## Cách dùng khi phản biện

- **O** là điều đọc được ở nguồn dẫn hoặc quan sát khi chạy. **I** là giả thuyết, phép suy ra, mức ảnh hưởng hoặc phương án. Mỗi hàng lệnh ghép giả thuyết ở cột I với **tất cả** vị trí nguồn O trên cùng hàng, kể cả khi một hàng có nhiều ca biên. Các đoạn ngay sau bảng ghi điều kiện có thể làm sai dự đoán. Ngoài các phép đo ghi rõ bên dưới, các ví dụ đều là suy luận.
- **O** · `AGENTS.md:1-3` đặt mặc định so từng bit, có kiểm biên và ngân sách. `AGENTS.md:8` xác định tập con Python là đầu vào đầu tiên. **I** · Điểm bắt đầu đối chiếu ở đây là cùng chương trình đã kiểm tra, cùng từ đầu vào, cùng số luồng, tắt các tùy chọn đổi độ chính xác. Tách lỗi đọc tệp, từ chối trước chạy, lỗi khi chạy và dữ liệu sau lỗi. Tách việc các backend đồng ý với nhau khỏi việc một quy tắc có căn cứ độc lập.
- Tên ngắn `cpu_ref.py` chỉ `synbit/cpu_ref.py`. Mọi tên tệp `.rs` không ghi thư mục nằm trong `rust/src/`. `file:12–15,20` là các dòng 12 tới 15 và dòng 20. Dùng `git show 3976074:rust/src/ptx.rs` hoặc mở tệp tại mốc trên để kiểm tra. Trong bảng, từ tám chữ số là hệ 16. Dấu và trị số nguyên thông thường được ghi theo hệ 10.

<a id="observations"></a>
## Phản ví dụ đã đo

**O** · Windows x64, Rust 1.92.0 bản release, Python 3.12.10, NumPy 2.5.5. `gpu` 0 là CUDA trên RTX 3050 Laptop, `vulkan` 0 là RTX 3050 Laptop (610.78), `vulkan` 1 là Intel UHD Graphics (101.6078). Số thứ tự theo máy này. `rust_core.vulkan_resident("devices")` trả đúng hai tên theo thứ tự trên. Mỗi phép thử dùng chương trình dựng trực tiếp, không có hạt ngẫu nhiên. Bảng sau ghi kết quả tại giao diện gọi, không suy ra mã máy phía sau.

| O · Trường hợp | Python | Rust CPU | CUDA 0 | Vulkan 0 | Vulkan 1 |
|---|---|---|---|---|---|
| F-NAN · FADD | `7fffffff` | `7fffffff` | `7fffffff` | `7fffffff` | **`7fc12345`** |
| F-NAN · FSUB | `7fffffff` | `7fffffff` | `7fffffff` | `7fffffff` | **`7fc12345`** |
| F-NAN · FMUL | `7fffffff` | `7fffffff` | `7fffffff` | `7fffffff` | **`7fc12345`** |
| Đối chứng FDIV | `7fffffff` | `7fffffff` | `7fffffff` | `7fffffff` | `7fffffff` |
| M1 · hai loại lỗi | E1, pc 3 | E1, pc 3 | E2 | E2 | E2 |
| M2 · lỗi đọc sau ghi | E1, pc 2 | E1, pc 2 | E1 | E1 | E1 |
| M2 · mảng bên gọi | `[1]` | `[1]` | `[0]` | `[0]` | `[0]` |

**O ·** F-NAN dùng một luồng, `CONST r1=7fc12345`, `CONST r2=3f800000`, `op r1,r1,r2`, `RET r1`. So toàn bộ từ trả về. Hai ca M1 và M2 được viết đầy đủ ở bảng sai khác về bộ nhớ. E1 là vượt chỉ số, E2 là hết ngân sách. Các kiểm thử ở `tests/d1_device_findings.py` so loại lỗi tách khỏi thông tin vị trí, và so mảng nguyên từ. Phép kiểm tra NaN tự động trong tệp này nhắm Vulkan 1, cột Vulkan 0 của NaN lấy từ lần chạy trực tiếp cùng chương trình. Không che payload, không dùng ngưỡng sai số.

**O · M6** · Chỉ gọi `rust_core.request("verify", ...)` và `rust_core.request("spirv", ...)`. Với 32765 và 32766 rào liên tiếp trước `RET r0`, cả hai chương trình đều qua `verify`. Từ đầu `OpSwitch` ở độ dời tính theo từ lần lượt là `131414 → ffff00fb` và `131418 → 000100fb`. Trường độ dài lần lượt là 65535 và **1**. Không đưa hai module này vào driver. **I** · Trường thứ hai không đủ chứa cả mã lệnh, bộ chọn và đích mặc định. Xem M6 về giới hạn mã hóa và `tests/test_isa_switch_width.py`.

**I** · Giả thuyết trước đối chiếu là cùng bit NaN, cùng loại lỗi, cùng trạng thái quan sát sau lỗi và luôn phát mã hợp lệ. F-NAN, M1, M2 và M6 lần lượt phản bác các giả thuyết đó trong phạm vi trên. Mảng sau lỗi thuộc hợp đồng M2. Các bảng Discrepancies phân biệt phần đã thấy với rủi ro chỉ suy từ mã.

**O · Địa chỉ kiểm chứng trong commit D1.** M1 và M2 ở `tests/d1_device_findings.py:15-66`, F-NAN ở `tests/d1_device_findings.py:69-96`, M6 ở `tests/test_isa_switch_width.py:9-36`. Ba nhóm bằng chứng về mã gốc lần lượt là `ptx.rs:128-136,170`, `spirv.rs:708-735`, `cpu.rs:355-385` cho lỗi, `cpu_ref.py:38-41`, `cpu.rs:253-254`, `ptx.rs:92-98`, `spirv.rs:323-329,583-585` cho NaN và `spirv.rs:163-165,1024-1054` cho bảng nhảy. Lệnh tái hiện và số ca xem [báo cáo D1](VERIFY_REPORT.md).

<a id="format"></a>
## Từ lệnh, tệp và kiểm tra trước khi chạy

**O** · `synbit/isa.py:23-86,151-156` và `rust/src/lib.rs:18-35,79-86,133-156` quy định 51 lệnh, đánh số từ 0. Mỗi lệnh là một từ, lần lượt từ byte thấp tới cao là `op, d, a, b`. Cột dạng ghi ba byte sau opcode. `r` chỉ thanh ghi, `k` là chỉ số hằng, `s` là vị trí mảng toàn cục, `h` là vị trí mảng dùng chung, `-` bắt buộc bằng 0. `tt` ghép `a + 256×b` thành địa chỉ lệnh tuyệt đối tính từ 0. `-t` và `rt` của Python được kéo dài tại `synbit/isa.py:85`. Thanh ghi là từ 32 bit, lệnh quyết định cách đọc có dấu, không dấu hay binary32. Các toán hạng nguồn được đọc trước khi ghi kết quả.

| I · Giả thuyết và ca thử bác bỏ | O · Python | O · Rust và điểm vào của GPU |
|---|---|---|
| Tệp là từ 32 bit little-endian. 11 từ đầu lần lượt là `54494253` (byte ASCII SBIT), phiên bản, số lệnh, số hằng, số thanh ghi, ngân sách, số vô hướng, số mảng, kiểu vô hướng đóng gói, kiểu mảng đóng gói, kiểu trả về. Mỗi kiểu chiếm hai bit từ thấp lên, 0/1/2/3 ứng với none/i32/u32/f32. v5 trở lên thêm số mảng chung rồi kích thước từng mảng. Tiếp theo là hằng, lệnh và CRC32. | synbit/progfile.py:12-32,48-57,86-96 | rust/src/progfile.rs:4-21,44-67,116-128 |
| Bản bên cạnh từng opcode là mức tối thiểu khi không có yêu cầu cao hơn. Lấy mức cao nhất trong v2 cơ sở, v3 nguyên tử, v4 SQRT, v5 có vùng chung hoặc lệnh 46–48, v6 nếu >64 thanh ghi, v7 có POPC/DP4A. Ví dụ 65 thanh ghi kèm POPC cần v7. Tệp phiên bản cao hơn mức cần thiết vẫn đọc được nếu có đúng cấu trúc. | synbit/progfile.py:13-19,35-45,62-70,78-83 | rust/src/progfile.rs:22-43,69-80,109-114. `AGENTS.md:1` yêu cầu giữ tương thích v2. Bình luận `rust/src/lib.rs:1` và `spirv.rs:1` chỉ nhắc v2–v5, hẹp hơn mã. |
| Thử cắt một byte, sửa magic, dùng bản 1 hoặc 8, sai tổng chiều dài, lật một bit phần thân mà giữ CRC, hoặc ghi bản dưới mức cần thiết nhưng CRC đúng. Đều phải bị từ chối trước khi chạy. CRC phủ toàn bộ byte trước từ cuối. | synbit/progfile.py:60-83,91-96, `CorruptError` rồi mới đến `verify` nếu giải mã được | rust/src/progfile.rs:7-16,69-114,119-128, lib.rs:180-187. CRC đối chiếu [RFC 1952 §8](https://www.rfc-editor.org/rfc/rfc1952.html#section-8), đa thức phản chiếu `edb88320`. Vị trí và chính sách lỗi thuộc SynBit. |
| 1–65535 lệnh, cuối là JMP hoặc RET. 1 + số vô hướng ≤ số thanh ghi ≤ 256. Tối đa 16 vô hướng, 8 mảng, 8 vùng chung mỗi vùng ≥1 từ, tổng ≤4096 từ. Chỉ kết quả có thể mang kiểu none. Ngân sách từ 0 đến 2147483647. | synbit/isa.py:12-21,163-180,198-200 | lib.rs:25-41,103-132,161-164. CPU cpu.rs:21, PTX ptx.rs:17, SPIR-V spirv.rs:1153 đều gọi `verify`. |
| Opcode 51, toán hạng bằng giới hạn, byte bỏ trống khác 0, đích đúng bằng số lệnh hoặc nguyên tử trên f32 đều bị từ chối kể cả ở mã không tới được. `k` chỉ biểu diễn được 0–255, dù bảng hằng có thể dài hơn. Đây là lỗi kiểm tra, không phải E1/E2. | synbit/isa.py:181-200, cpu_ref.py:101 | lib.rs:133-164, cùng ba điểm vào trên. Các đường nhận `Program` không tự kiểm lại CRC của một tệp đã giải mã. |

**I · Giới hạn.** Các quy tắc đóng gói và phiên bản là riêng của SynBit, không do IEEE, PTX hoặc SPIR-V quy định. Hai bộ đọc cùng chấp nhận một tệp chưa chứng minh tệp đúng ý tác giả. Ví dụ, đặt lại CRC sau khi thay bằng một hằng khác vẫn có thể cho chương trình hợp lệ. `synbit/progfile.py:60-83` trả `Program` trước khi kiểm toán hạng, trong khi `rust/src/progfile.rs:109-114` kiểm ngay trong `from_words`. Đối chiếu API `decode` ở cả hai mới cùng tầng. Không dùng số nguyên Python tùy ý ngoài miền u32 để kết luận về tệp.

<a id="integers"></a>
## Chuyển từ, số nguyên và thao tác bit

**I ·** Đặt `x = r[a]`, `y = r[b]` trước lệnh nếu trường tương ứng là thanh ghi. Đọc số có dấu theo bù hai. Kết quả ghi vào `r[d]` trừ NOP. Không lệnh nào ở phần này tự tạo E1/E2, kể cả chia 0. Dòng kiểm tra chung cho từng ca là `cpu_ref.py:8,26-27,140-149` (che 32 bit sau mỗi phép), `cpu.rs:280-295` (đọc vào biến trước khi ghi), `ptx.rs:67-91` (nhãn từng lệnh và thanh ghi tạm khi chia), `spirv.rs:753-769,952-954` (ghi sau khi tính). Lệnh có thể dùng `d=a` hoặc `d=b` nếu đó là thanh ghi. Kiểu lệnh theo `lib.rs:18-35`, phiên bản theo `progfile.rs:22-43`.

**O · Nguồn của cột chuẩn.** T là [PTX ISA 7.0, §9.7](https://docs.nvidia.com/cuda/archive/11.0/parallel-thread-execution/index.html), S là [SPIR-V 1.6 rev. 8, §3.3](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html). Sau T và S là tên lệnh hoặc số mục đầy đủ. P là [Python Language Reference §6.7](https://docs.python.org/3/reference/expressions.html#binary-arithmetic-operations) cho quy tắc chia xuống và số dư. Các ngoại lệ của SynBit được phân biệt ngay sau bảng.

| Lệnh · dạng · bản | I · Kết quả và ca biên | O · Python | O · Rust CPU | O · PTX | O · SPIR-V | Chuẩn áp dụng |
|---|---|---|---|---|---|---|
| 0 `NOP` · `---` · v2 | Chỉ đi tiếp, không đổi thanh ghi, kể cả `r0`. Đặt cuối tệp bị từ chối. | cpu_ref.py:139-149,181-194 không có nhánh | cpu.rs:281-290 | ptx.rs:70-72 | spirv.rs:769, structure.rs:79-84 | SynBit bỏ lệnh, đối chiếu S OpNop |
| 1 `CONST` · `rk-` · v2 | Nạp từ hằng thứ a, kể cả chỉ số 255 nếu đủ bảng. `ff800001` giữ mọi bit | cpu_ref.py:148-149 | cpu.rs:291 | ptx.rs:72 | spirv.rs:268-275,770 | T mov, S OpConstant |
| 2 `MOV` · `rr-` · v2 | Sao chép x, `80000000` giữ dấu, tự sao chép `7fc12345` không đổi | cpu_ref.py:78,146-147 | cpu.rs:283-292 | ptx.rs:73 | spirv.rs:760-771,952-954 | T mov.b32, S OpLoad/OpStore |
| 3 `ADD` · `rrr` · v2 | 32 bit thấp x+y. `7fffffff + 1 → 80000000`, `ffffffff + 1 → 00000000` | cpu_ref.py:62,145 | cpu.rs:293 | ptx.rs:74-76 | spirv.rs:772 | T add.u32, S OpIAdd |
| 4 `SUB` · `rrr` · v2 | 32 bit thấp x−y. `80000000 − 1 → 7fffffff`, `0 − 1 → ffffffff` | cpu_ref.py:62,145 | cpu.rs:294 | ptx.rs:74-76 | spirv.rs:773 | T sub.u32, S OpISub |
| 5 `MUL` · `rrr` · v2 | 32 bit thấp xy. `80000000 × 2 → 00000000`, `ffffffff × ffffffff → 00000001` | cpu_ref.py:62,145 | cpu.rs:295 | ptx.rs:74-76 | spirv.rs:774 | T mul.lo.u32, S OpIMul |
| 6 `IDIV` · `rrr` · v2 | Có dấu, chia xuống. Mẫu 0 → `00000000`. `80000000 / ffffffff → 80000000` | cpu_ref.py:26-27,63,145 | cpu.rs:296-308 | ptx.rs:78-90 | spirv.rs:775-807 | P, T div/rem/neg, S OpUDiv/OpISub/OpSelect |
| 7 `IMOD` · `rrr` · v2 | Dư bằng 0 hoặc cùng dấu mẫu. Mẫu 0 hay −1 → `00000000` kể cả tử `80000000` | cpu_ref.py:26-27,64,145 | cpu.rs:296-310 | ptx.rs:78-90 | spirv.rs:775-807 | P, T div/rem, S OpUDiv/OpIMul/OpISub/OpIAdd |
| 8 `UDIV` · `rrr` · v2 | Không dấu, chia xuống. Mẫu 0 → 0. `ffffffff / 2 → 7fffffff`, `80000000 / ffffffff → 0` | cpu_ref.py:65,145 | cpu.rs:314 | ptx.rs:78-81,87-90 | spirv.rs:809-814 | T div.u32, S OpUDiv/OpSelect |
| 9 `UMOD` · `rrr` · v2 | Không dấu. Mẫu 0 → 0. `ffffffff % 2 → 1`, `80000000 % ffffffff → 80000000` | cpu_ref.py:65,145 | cpu.rs:315 | ptx.rs:78-81,87-90 | spirv.rs:809-814 | T rem.u32, S OpUMod/OpSelect |
| 14 `EQ` · `rrr` · v2 | Bằng nguyên từ. `80000000` và 0 → 0, hai `7fc12345` → 1 | cpu_ref.py:68 | cpu.rs:320 | ptx.rs:100-104 | spirv.rs:840-843 | T setp.eq, S OpIEqual |
| 15 `NE` · `rrr` · v2 | Khác nguyên từ. Cùng hai cặp trên → 1 và 0 | cpu_ref.py:68 | cpu.rs:321 | ptx.rs:100-104 | spirv.rs:840-843 | T setp.ne, S OpINotEqual |
| 16 `ILT` · `rrr` · v2 | Nhỏ hơn có dấu. `80000000` so với `7fffffff` → 1, bằng nhau → 0 | cpu_ref.py:26-27,69 | cpu.rs:322 | ptx.rs:100-104 | spirv.rs:844-848 | T setp.lt.s32, S OpSLessThan |
| 17 `ILE` · `rrr` · v2 | Nhỏ hơn hoặc bằng có dấu. Cùng hai ca trên → 1 và 1 | cpu_ref.py:26-27,69 | cpu.rs:323 | ptx.rs:100-104 | spirv.rs:844-848 | T setp.le.s32, S OpSLessThanEqual |
| 18 `ULT` · `rrr` · v2 | Nhỏ hơn không dấu. Cùng hai ca → 0 và 0 | cpu_ref.py:70 | cpu.rs:324 | ptx.rs:100-104 | spirv.rs:844-848 | T setp.lt.u32, S OpULessThan |
| 19 `ULE` · `rrr` · v2 | Nhỏ hơn hoặc bằng không dấu. Cùng hai ca → 0 và 1 | cpu_ref.py:70 | cpu.rs:325 | ptx.rs:100-104 | spirv.rs:844-848 | T setp.le.u32, S OpULessThanEqual |
| 24 `AND` · `rrr` · v2 | Giao từng bit. `aaaaaaaa` với `55555555` → `00000000`, với `ffffffff` giữ x | cpu_ref.py:73 | cpu.rs:330 | ptx.rs:74-76 | spirv.rs:850 | T and.b32, S OpBitwiseAnd |
| 25 `OR` · `rrr` · v2 | Hợp từng bit. Hai mẫu xen kẽ trên → `ffffffff`, với 0 giữ x | cpu_ref.py:73 | cpu.rs:331 | ptx.rs:74-76 | spirv.rs:851 | T or.b32, S OpBitwiseOr |
| 26 `XOR` · `rrr` · v2 | Bit khác nhau. Hai mẫu xen kẽ → `ffffffff`, x với x → `00000000` | cpu_ref.py:73 | cpu.rs:332 | ptx.rs:74-76 | spirv.rs:852 | T xor.b32, S OpBitwiseXor |
| 27 `SHL` · `rrr` · v2 | Dịch trái, bỏ bit tràn. Với x=`80000001`, y=31,32,33,`ffffffff` lần lượt → `80000000`, `80000001`, `00000002`, `80000000` | cpu_ref.py:74,145 | cpu.rs:333 | ptx.rs:106 | spirv.rs:853-858 | T shl, S OpShiftLeftLogical |
| 28 `SHR` · `rrr` · v2 | Dịch phải chèn 0. Cùng bốn ca → `00000001`, `80000001`, `40000000`, `00000001` | cpu_ref.py:74,145 | cpu.rs:334 | ptx.rs:106 | spirv.rs:853-858 | T shr.u32, S OpShiftRightLogical |
| 29 `SAR` · `rrr` · v2 | Dịch phải lặp bit dấu. Cùng bốn ca → `ffffffff`, `80000001`, `c0000000`, `ffffffff` | cpu_ref.py:26-27,75,145 | cpu.rs:335 | ptx.rs:106 | spirv.rs:853-858 | T shr.s32, S OpShiftRightArithmetic |
| 30 `NOT` · `rr-` · v2 | Phủ định logic. Chỉ `00000000` cho 1. `80000000` và `ffffffff` cho 0 | cpu_ref.py:78,147 | cpu.rs:336 | ptx.rs:107 | spirv.rs:859-862 | T setp.eq/selp, S OpIEqual/OpSelect |
| 49 `POPC` · `rr-` · v7 | Đếm bit 1. `0 → 00000000`, `80000000 → 00000001`, `ffffffff → 00000020` | cpu_ref.py:83,147 | cpu.rs:402 | ptx.rs:147 | spirv.rs:823-826 | T popc.b32, S OpBitCount |
| 50 `DP4A` · `rrr` · v7 | Cộng bốn tích của byte cùng vị trí đọc theo i8, khởi đầu 0. `80808080` với chính nó → `00010000`, với `7f7f7f7f` → `ffff0200` | cpu_ref.py:54-57,61,145 | cpu.rs:404-409 | ptx.rs:27-35,148-156 | spirv.rs:827-839 | T dp4a.s32.s32/bfe.s32/mad.lo, S OpBitFieldSExtract/OpIMul/OpIAdd |

### Các điểm có thể làm sai giả thuyết

- **I · 0–5.** Nếu có chuyển qua số thực, hằng NaN báo hiệu có thể đổi bit. Nếu bão hòa, cộng 1 tại cực đại i32 sẽ dừng ở `7fffffff`. **O** · Các dòng 0–5 dùng trực tiếp từ, che bằng `ffffffff`, `wrapping_*`, lệnh PTX u32 hoặc tích thấp và các lệnh S §3.3.13. T §§9.7.1.1–3, 9.7.8.2 và S §§3.3.7–8 áp dụng. NOP chỉ làm tăng pc, kể cả khi bị loại ở đường có cấu trúc.
- **I · 6–9.** Với mẫu y khác 0, trước khi thu về 32 bit, `q=floor(x/y)`, `r=x−qy`. Cặp thương, dư có dấu dự kiến cho (−7,3) là `fffffffd,00000002`, cho (7,−3) là `fffffffd,fffffffe`, cho (−7,−3) là `00000002,ffffffff`, cho (−6,3) là `fffffffe,00000000`. Với (1,−2147483648) dự kiến `ffffffff,80000001`. Hai dấu khác nhau chỉ phải điều chỉnh phép chia cắt về 0 khi có dư. P chỉ làm căn cứ cho trường hợp mẫu khác 0.
- **O ·** Python dùng `//` và `%` có điều kiện. Rust mở rộng lên i64 rồi trừ 1 ở thương và cộng mẫu vào dư khi cần. PTX sao chép trước khi xóa đích, tránh đè nguồn, nhảy qua phép chia cho 0 và dùng `neg.s32` hoặc 0 cho mẫu −1. SPIR-V thay mẫu đặc biệt bằng 1, chia độ lớn **không dấu**, tính dư bằng phép trừ, dựng lại dấu và chọn kết quả đặc biệt sau cùng. Nhánh không dấu cũng bảo vệ mẫu 0. Xem các hàng 6–9 và `spirv.rs:783-791`, `docs/PAPER_NOTES.md:37` về `OpSRem`. T §§9.7.1.8–9, 9.7.1.11 và S §3.3.13 không buộc SynBit trả 0 khi chia 0. S không xác định hành vi của `OpUDiv` hoặc `OpUMod` nếu thật sự truyền mẫu 0. Vì vậy cần kiểm tra thứ tự bảo vệ trước phép chia.
- **I · 14–19, 24–30.** Tất cả kết quả logic và so sánh là `00000001` hoặc `00000000`. Bit dấu không làm đổi kết quả phép bằng. Dùng NOT như đảo bit sẽ sai ngay với 0. **O** · `cpu_ref.py:68-78,145-147`, `cpu.rs:320-336`, `ptx.rs:100-107`, `spirv.rs:310-313,840-862` dùng phép so hoặc chọn số nguyên (T §§9.7.5.2–3, S §3.3.15). T §§9.7.7.1–3, 9.7.7.8–9 và S §3.3.14 mô tả phép bit. Cả ba phép dịch che `y & 31` trước khi dịch. T giới hạn lượng dịch quá lớn về độ rộng từ, S không cho kết quả số xác định nếu lượng dịch ≥ độ rộng. Chính mặt nạ của SynBit khiến 32 thành 0 và 33 thành 1.
- **I · 49–50.** Nếu dùng byte không dấu thì mẫu `80` nhân `7f` sẽ sai dấu. Nếu cộng cả thanh ghi đích cũ, trường hợp đích trùng nguồn sẽ thay đổi. Bốn tích trong [−16256,16384] cho tổng trong [−65024,65536], vừa i32. **O** · Đường PTX từ sm_61 truyền hằng 0 làm số cộng, đường cũ tích lũy riêng vào `%t3` rồi mới ghi đích. SPIR-V tách có mở rộng dấu ở độ dời 0,8,16,24 với độ rộng 8. Xem hai hàng 49–50, T §§9.7.1.4, 9.7.1.14, 9.7.1.19, 9.7.1.21 và S §§3.3.13–14.
- **O ·** Phép chọn opcode ở đầu vào được kiểm tra chéo tại `synbit/compiler.py:153,201,221,313-320` và `rust/src/compiler.rs:285-319,424,510,532`. **I** · Việc chọn đúng lệnh và việc thi hành đúng lệnh là hai câu hỏi riêng.

### Discrepancies · Phép chia có dấu

| Mã · backend | Hành vi đang xét | O · Bằng chứng | I · Lựa chọn | I · Tác động |
|---|---|---|---|---|
| I-REM · PTX | Chỉnh thương và dư từ phép chia cắt về 0 sang chia xuống | `ptx.rs:86` kiểm khác dấu và dư khác 0. T §9.7.1.9 nêu phần dư khi có số âm phụ thuộc máy. `cpu_ref.py:63-64`, `cpu.rs:296-310`, `spirv.rs:785-807` không dựa vào lệnh PTX này. | Ghi điều kiện về phép chia của đích hoặc yêu cầu chứng cứ cho từng đích. | Nếu đã chia xuống rồi vẫn chỉnh, (−7,3) có thể thành (−4,5). Đây là khoảng trống bảo đảm của chuẩn 7.0, chưa quan sát lỗi máy. |

<a id="floats"></a>

## Số thực và chuyển kiểu

**O · Cách đọc.** Mỗi hàng bên dưới dẫn tới bốn đường chạy của cùng lệnh. `cpu_ref.py` nằm trong `synbit/`, các tệp `.rs` nằm trong `rust/src/`. Cột **I** nêu giả thuyết có thể bị bác bỏ ngay khi lệch một bit. Các cột **O** mô tả mã nguồn và chỉ ra chỗ cần kiểm tra cho **từng** ví dụ trên hàng đó. Các ví dụ là dự đoán khi đọc mã. Số đo thực tế được ghi riêng. Mã lệnh và toán hạng theo `rust/src/lib.rs:18-34`, phiên bản tối thiểu theo `rust/src/progfile.rs:22-42`.

**O · Nguồn đối chiếu cho phần số thực.**

- **IEEE** là [IEEE 754-2019](https://standards.ieee.org/ieee/754/6210/). §3.4 và bảng 3.5 định nghĩa binary32. §4.3.1 quy định làm tròn gần nhất, nếu cách đều thì chọn số có bit cuối chẵn (RNE). §§6.1–6.3 và 7.2–7.5 áp dụng cho vô cực, NaN, dấu, phép tính không hợp lệ, chia cho 0, tràn và hụt dưới.
- **PTX** là [PTX ISA 7.0](https://docs.nvidia.com/cuda/archive/11.0/parallel-thread-execution/index.html) theo `ptx.rs:18-36`. **SPV** là [SPIR-V 1.6, revision 8](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html), tra theo tên lệnh. Mô-đun sinh ra ghi **1.3** với `SPV_KHR_float_controls` (`spirv.rs:1156-1166,1351-1359`). **VK** là [Vulkan, phụ lục môi trường SPIR-V](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html), mục *Precision and Operation of SPIR-V Instructions*, gồm *Evaluation of Expressions* và bảng *Precision of Core SPIR-V Instructions*.

**I · Miền kiểm tra.** Bắt đầu từ các từ 32 bit trong thanh ghi, môi trường số thực mặc định, không bật `fast`. Từng lệnh này ghi một từ vào `d`. Không có nhánh tạo lỗi ISA riêng cho NaN, chia thực cho 0, tràn, hụt dưới hay chuyển kiểu ngoài miền. Cờ ngoại lệ trong IEEE §7 và cơ chế báo lỗi của SynBit là hai vấn đề khác nhau. Căn cứ là từng nhánh dưới đây và `cpu_ref.py:103,144-147`. Không suy kết luận này cho lỗi khởi tạo thiết bị, mã lệnh sai hay lỗi nạp dữ liệu.

**O · Ký hiệu.** Các mẫu tám chữ số đều ở hệ 16. `+0=00000000`, `−0=80000000`, `+∞=7f800000`, `−∞=ff800000`, `m=00000001` là số dương nhỏ nhất dưới chuẩn, `n=00800000` là số dương chuẩn nhỏ nhất, `M=7f7fffff` là số hữu hạn lớn nhất. Dùng cả `7fc12345` (NaN yên lặng) và `ff800001` (NaN báo hiệu theo cách mã hóa khuyến nghị) để thử thay đổi dấu và phần dữ liệu của NaN (IEEE §§3.4, 6.2.1). Hai mẫu kết quả bắt buộc `A=7fffffff`, `Q=7fc00000` lấy từ `docs/PAPER_NOTES.md:779`, `cpu_ref.py:38-51` và `cpu.rs:253-254,410-414`. IEEE §§6.2.3, 6.3 không ấn định hai mẫu đó. Việc thay mọi NaN bằng một hằng có thể làm mất dữ liệu chẩn đoán mà §6.2.3 khuyến nghị giữ.

### Cộng, trừ, nhân, chia

**I · Giả thuyết chung.** Mỗi toán hạng là `f32`. Mỗi phép tính làm tròn riêng theo RNE, giữ số dưới chuẩn và thay mọi kết quả NaN bằng `A`, kể cả khi một hay hai đầu vào là NaN. Với tổng triệt tiêu chính xác, kết quả là `+0` trừ khi cả hai số hạng sau khi đổi phép trừ thành cộng đều là `−0`. Với tích và thương có kết quả khác NaN, dấu là XOR hai dấu kể cả khi kết quả là 0 hoặc vô cực. Áp dụng IEEE §§4.3.1, 5.4.1, 6.1–6.3, 7.2–7.5 cho từng hàng. PTX §9.7.3, SPV §§3.2.5, 3.3.11, 3.3.13 và VK giới hạn điều có thể suy ra về mã GPU.

| Lệnh · dạng · bản | I · Ví dụ để bác bỏ giả thuyết | O · Python | O · Rust CPU | O · CUDA | O · Vulkan |
|---|---|---|---|---|---|
| 10 `FADD` · `rrr` · v2 | `−0 + −0 → −0`, `−0 + +0 → +0`, `m + m → 00000002`, `1 + 2⁻²⁴ → 3f800000`, `M + M → +∞`, `−∞ + 1 → −∞`, `+∞ + −∞ → A` | `cpu_ref.py:38-41,66` cộng rồi thay NaN | `cpu.rs:253-254,316` thay NaN | `ptx.rs:92-98` dùng `add.rn.f32`, PTX §9.7.3.3 | `spirv.rs:323-329,815` dùng `OpFAdd` |
| 11 `FSUB` · `rrr` · v2 | `−0 − +0 → −0`, `−0 − −0 → +0`, `n − 007fffff → m`, `−M − M → −∞`, `1 − −∞ → +∞`, `+∞ − +∞ → A` | `cpu_ref.py:38-41,66` trừ rồi thay NaN | `cpu.rs:253-254,317` thay NaN | `ptx.rs:92-98` dùng `sub.rn.f32`, PTX §9.7.3.4 | `spirv.rs:323-329,816` dùng `OpFSub` |
| 12 `FMUL` · `rrr` · v2 | `−0 × −1 → +0`, `n × 0.5 → 00400000`, `−m × 0.5 → −0`, `M × 2 → +∞`, `−∞ × 2 → −∞`, `±0 × ±∞ → A` | `cpu_ref.py:38-41,67` nhân rồi thay NaN | `cpu.rs:253-254,318` thay NaN | `ptx.rs:92-98` dùng `mul.rn.f32`, PTX §9.7.3.5 | `spirv.rs:323-329,817` dùng `OpFMul` |
| 13 `FDIV` · `rrr` · v2 | `1 / −0 → −∞`, `−0 / 1 → −0`, `1 / −∞ → −0`, `−∞ / −2 → +∞`, `0 / 0 → A` và `∞ / ∞ → A` với mọi dấu, `m / m → 3f800000`, `m / 2 → +0`, `n / 2 → 00400000`, `M / 0.5 → +∞`, `1 / 3 → 3eaaaaab` | `cpu_ref.py:30-41,67,103` chia NumPy, thay NaN | `cpu.rs:253-254,319` thay NaN | `ptx.rs:92-98` dùng `div.rn.f32`, PTX §9.7.3.8 | `spirv.rs:818,478-502,575-585` xét NaN sau cùng để ghi đè kết quả 0 hoặc vô cực |

**O · Tìm phản chứng cho cách làm tròn.** `ptx.rs:8-16,92-98` có một đường khác cho phép hợp nhất phép tính và dùng `div.full`. Đường mặc định phát `.rn` không có `.ftz`. `spirv.rs:323-329` đánh dấu `NoContraction` rồi đổi kiểu giữ nguyên bit cho cộng, trừ, nhân. `spirv.rs:1156-1166,1351-1355` yêu cầu giữ dấu 0, vô cực, NaN và RNE, nhưng chỉ yêu cầu `DenormPreserve` có điều kiện. Các cờ này không ấn định mẫu NaN (SPV §3.2.5, `SignedZeroInfNanPreserve`). Các giới hạn **F-NAN** và **F-DEN** dưới đây áp dụng cho cả bảng.

**O · Riêng FDIV.** `spirv.rs:396-419,422-462,486-488` chỉ thử đường nhanh khi hai đầu vào và số mũ dự kiến của thương thuộc miền chuẩn hữu hạn. `OpFDiv` ước lượng thương hai phần định trị đã chuẩn hóa. Mã chặn ước lượng trong [1,2] rồi dùng hai phép so sánh `2 × abs(phần dư)` với một và ba lần mẫu số để sửa tối đa hai đơn vị. VK quy định biên 2,5 ULP cho `OpFDiv` với mẫu số ở đây trong [2²³,2²⁴). Đường còn lại chuẩn hóa số dưới chuẩn, chia 26 bước, giữ thông tin bit bị mất và làm tròn bằng bit kế, phần đuôi và tính chẵn lẻ (`spirv.rs:504-580`). **I ·** Biên của ước lượng không phải dung sai của SynBit. Phản ví dụ cần tìm là kết quả cuối lệch một bit ở chỗ sửa thương hoặc khi vượt ranh giới số chuẩn. Một điểm giữa chính xác trong phép chia chuẩn hóa đòi hỏi `ma × 2²⁴ = (2k+1) × mb`, bất khả thi với `0 < mb < 2²⁴`. Lập luận này không loại trừ điểm giữa ở đường dưới chuẩn như `m / 2`.

### So sánh

**I ·** Đọc hai toán hạng `f32`, ghi `00000001` nếu đúng, `00000000` nếu sai. Với một hoặc hai NaN, kể cả hai mẫu bit giống hệt nhau, chỉ `FNE` đúng. Áp dụng cho từng hàng theo IEEE §5.11, PTX §§9.7.5.2–9.7.5.3, SPV §§3.3.14–3.3.15 và VK. Bốn cặp thử theo thứ tự là `(NaN,NaN)`, `(−0,+0)`, `(−m,+0)`, `(−∞,+∞)`.

| Lệnh · dạng · bản | I · Điều kiện và bốn kết quả | O · Python | O · Rust CPU | O · CUDA | O · Vulkan |
|---|---|---|---|---|---|
| 20 `FEQ` · `rrr` · v2 | Bằng nhau, có thứ tự · 0 1 0 0 | `cpu_ref.py:71` | `cpu.rs:326` | `ptx.rs:100-104` dùng `eq` | `spirv.rs:333-353,374-381,849` so bằng, ghép hai số 0 |
| 21 `FNE` · `rrr` · v2 | Phủ định FEQ · 1 0 1 1 | `cpu_ref.py:71` | `cpu.rs:327` | `ptx.rs:100-104` dùng `neu` | `spirv.rs:333-353,374-381,849` có `OpFUnordNotEqual` hoặc phủ định FEQ |
| 22 `FLT` · `rrr` · v2 | Nhỏ hơn, có thứ tự · 0 0 1 1 | `cpu_ref.py:72` | `cpu.rs:328` | `ptx.rs:100-104` dùng `lt` | `spirv.rs:333-350,355-369,374-381,849` loại cặp hai số 0 |
| 23 `FLE` · `rrr` · v2 | Nhỏ hơn hoặc bằng, có thứ tự · 0 1 1 1 | `cpu_ref.py:72` | `cpu.rs:329` | `ptx.rs:100-104` dùng `le` | `spirv.rs:333-350,355-364,369-381,849` nhận cặp hai số 0 |

**O · Tìm phản chứng.** PTX `ne` sẽ sai với NaN nên cần kiểm tra đúng hậu tố `neu`. SPIR-V có cả phép so sánh trực tiếp và cách xếp thứ tự bằng số nguyên, ghi 1 hoặc 0 tại `spirv.rs:310-313`. `docs/PAPER_NOTES.md:37` ghi nhận nguy cơ coi số dưới chuẩn là 0. `vulkan.rs:279-283,560-561,618-626,674-677,705-715` có thể tắt so sánh trực tiếp khi thử sai. **I ·** Nếu `−m` bị coi là 0, cả FEQ, FNE và FLT ở cặp thứ ba sẽ đảo kết quả. Đổi thứ tự thành `(+m,+0)` để thử thêm FLE, dự kiến 0, nếu mất `m` sẽ thành 1.

### Đổi dấu, chuyển kiểu và căn bậc hai

**I ·** Tất cả các lệnh sau đọc `a` và ghi `d`. Với `F2I` và `F2U`, giả thuyết chung là cả hai dấu 0, mọi số dưới chuẩn, NaN và hai vô cực đều cho từ nguyên `00000000`. Dùng thêm số ngay sát mỗi biên để phân biệt quy tắc trả 0 ngoài miền với cách ép bão hòa về số lớn nhất hoặc nhỏ nhất. IEEE §§5.4.1, 5.8, 7.2 mô tả chuyển đổi và trường hợp không hợp lệ. Trả 0 ngoài miền là quy ước riêng tìm thấy trong mã. PTX §9.7.8.14 (`cvt`), SPV §§3.2.5, 3.3.11 và VK áp dụng cho cả bốn lệnh chuyển kiểu.

| Lệnh · dạng · bản | I · Giả thuyết và ca phân biệt | O · Python | O · Rust CPU | O · CUDA | O · Vulkan |
|---|---|---|---|---|---|
| 31 `FNEG` · `rr-` · v2 | Chỉ đảo bit 31. `±0 → ∓0`, `±∞ → ∓∞`, `m → 80000001`, `7fc12345 → ffc12345`, `ff800001 → 7f800001`. IEEE §§5.5.1, 6.3 | `cpu_ref.py:78` XOR | `cpu.rs:337` XOR | `ptx.rs:108` dùng `xor.b32` (PTX §9.7.7.3), tránh `neg.f32` có NaN không xác định mẫu (§9.7.3.10) | `spirv.rs:863-866` dùng `OpBitwiseXor` (SPV §3.3.14) |
| 32 `I2F` · `rr-` · v2 | Đọc có dấu, RNE. `0 → +0`, `ffffffff → bf800000`, `80000000 → cf000000`, `7fffffff → 4f000000`, `01000001 → 4b800000` | `cpu_ref.py:26-27,79` đổi dấu trước | `cpu.rs:338` qua `i32` | `ptx.rs:109` dùng `cvt.rn.f32.s32` | `spirv.rs:867-876` dùng `OpBitcast` rồi `OpConvertSToF` |
| 33 `U2F` · `rr-` · v2 | Đọc không dấu, RNE. `0 → +0`, `80000000 → 4f000000`, `ffffffff → 4f800000`, `01000001 → 4b800000`, `01000003 → 4b800002` | `cpu_ref.py:79` dùng trực tiếp số nguyên | `cpu.rs:339` từ `u32` | `ptx.rs:109` dùng `cvt.rn.f32.u32` | `spirv.rs:867-876` dùng `OpConvertUToF` |
| 34 `F2I` · `rr-` · v2 | Trong [−2³¹, 2³¹) cắt về 0. `bfe00000 → ffffffff` (−1,75 → −1), `cf000000 → 80000000`, `4effffff → 7fffff80`. Ngoài miền như `cf000001`, `4f000000` cho 0 | `cpu_ref.py:80,147` kiểm tra rồi che 32 bit | `cpu.rs:340-346` kiểm tra miền trước ép kiểu | `ptx.rs:110-113` mặc định 0, có điều kiện mới `cvt.rzi.s32.f32` | `spirv.rs:878-899` chọn nguồn an toàn rồi `OpConvertFToS` |
| 35 `F2U` · `rr-` · v2 | Trong [0, 2³²) cắt về 0. `3fe00000 → 00000001`, `4f000000 → 80000000`, `4f7fffff → ffffff00`. Ngoài miền như `bf800000`, `4f800000` cho 0 | `cpu_ref.py:81,147` kiểm tra trước | `cpu.rs:347-353` kiểm tra miền trước ép kiểu | `ptx.rs:110-113` mặc định 0, có điều kiện mới `cvt.rzi.u32.f32` | `spirv.rs:878-899` chọn nguồn an toàn rồi `OpConvertFToU` |
| 45 `SQRT` · `rr-` · v4 | RNE. `−0 → −0`, `+0 → +0`, `+∞ → +∞`, `m → 1a3504f3`, `n → 20000000`. Mọi NaN hoặc số âm khác −0, gồm `−m`, `−1`, `−∞`, cho `Q`. IEEE §§5.4.1, 6.2–6.3, 7.2 | `cpu_ref.py:44-51,82` xét âm và NaN, căn qua `math.sqrt` rồi thu về f32 | `cpu.rs:410-414` thay NaN sau `sqrt` | `ptx.rs:115-117` dùng `sqrt.rn.f32`, `setp.nan` rồi ghi 2143289344 (PTX §§9.7.3.15, 9.7.5.2) | `spirv.rs:819-822,603-665` tách −0, căn bằng số nguyên, chọn `Q` cuối cùng (SPV §§3.3.13–15) |

**O · Tìm phản chứng.** Với chuyển từ số nguyên, xem [Rust Reference, Numeric cast](https://doc.rust-lang.org/reference/expressions/operator-expr.html#numeric-cast) và chế độ `RoundingModeRTE` tại `spirv.rs:1156-1166,1351-1355`. Với chiều ngược, SPV §3.3.11 quy định cắt về 0, không cho kết quả nguyên đáng tin cậy nếu đích không chứa nổi kết quả. Mã ở `spirv.rs:881-899` so sánh có thứ tự rồi thay đầu vào sai miền bằng 0 **trước** khi đổi kiểu. PTX chép nguồn sang thanh ghi tạm trước khi đặt đích về 0 (`ptx.rs:112`), kể cả nếu `d=a`. **I ·** Hai số `01000001` và `01000003` là hai điểm giữa liên tiếp, phân biệt RNE với luôn cắt xuống hoặc luôn làm tròn lên. Do làm tròn lên tại biên trên, ghép `I2F → F2I` cho `7fffffff` hay `U2F → F2U` cho `ffffffff` đều có thể trả 0 theo đúng giả thuyết.

**O · Tìm phản chứng cho SQRT.** [Rust, f32::sqrt](https://doc.rust-lang.org/std/primitive.f32.html#method.sqrt) quy định kết quả căn đã làm tròn. [Python, math](https://docs.python.org/3/library/math.html) nêu sự phụ thuộc của CPython vào thư viện C. `cpu_ref.py:45-51` dựa vào căn qua độ chính xác 53 bit, trong khi `spirv.rs:618-661` chuẩn hóa đầu vào, tính 25 bit rồi làm tròn lên nếu bit dư bật. **I ·** Để căn dương nằm đúng giữa hai giá trị f32 liên tiếp, bình phương của trung điểm phải biểu diễn được bằng f32. Trong miền căn dương của đầu vào f32, trung điểm có phần định trị nguyên lẻ 25 bit nhân với lũy thừa của 2. Bình phương giữ tính lẻ và cần ít nhất 49 bit, vượt 24 bit. Điều này giải thích cách xử lý điểm giữa, chưa chứng minh mọi bước tính hay mọi thư viện toán hoạt động đúng.

### Những đường thực thi có thể bị nhầm khi đối chiếu

- **O ·** Hai trình biên dịch chọn mã số thực tại `synbit/compiler.py:157,205-215,313,330-340` và `rust/src/compiler.rs:285-288,428,443-464,539-554`. `synbit/rust_core.py:155-159` nhận mảng từ `uint32` nhưng đổi tham số thực qua `np.float32`. **I ·** Muốn đối chiếu NaN báo hiệu ban đầu, cần biết cả mẫu bit tại đầu vào thanh ghi. Tham số đã qua chuyển kiểu có thể mất thông tin.
- **O ·** `synbit/rust_core.py:170-183` có thể dùng ISPC khi chọn CPU. Kiểm tra điều kiện ở `synbit/ispc_cpu.py:39-40,253-267`. Áp dụng cho bảng trên, `synbit/ispc_translate.py:296-306,320,323-329` kiểm tra miền F2I/F2U, thay NaN số học bằng `A`, thay NaN căn bằng `Q`, so sánh trực tiếp, XOR đổi dấu và ép kiểu I2F/U2F. **I ·** Nhãn CPU riêng lẻ chưa đủ xác định có chạy bộ thông dịch Rust.
- **O ·** CUDA C ở hai chế độ `native`, `interp` (`synbit/backends.py:227-251`, `synbit/cuda.py:189-196`) dùng các biểu thức tại `synbit/isa.py:37-40,47-50,58-62,72,90-91,107-117`. Cả hai so sánh bằng toán tử C, đổi dấu bằng XOR, ép kiểu số nguyên sang số thực, kiểm tra miền khi đổi ngược và thay NaN căn bằng `Q`. Bốn phép số học chỉ đổi lại thành từ nguyên, không ép về `A`. **I ·** Mã này không tự bảo đảm một mẫu NaN cho cộng, trừ, nhân, chia.

### Discrepancies về số thực khi đọc mã

| Mã · backend | Hành vi | Bằng chứng O | I · Đánh giá theo hợp đồng | Ảnh hưởng I |
|---|---|---|---|---|
| F-NAN · CUDA PTX, Vulkan so với Python, Rust CPU | Python và Rust bắt buộc `A`. PTX để phần cứng quyết định ở cả bốn phép. SPIR-V chỉ ép `A` cho FDIV | `cpu_ref.py:38-41`, `cpu.rs:253-254`, `ptx.rs:92-98`, `spirv.rs:323-329,583-585,815-818`. PTX §9.7.3 không ấn định mẫu NaN, SPV §3.2.5 không bảo đảm các bit. `docs/PAPER_NOTES.md:779` nêu kết luận mạnh hơn | Lỗi sinh mã ở float_op, thiếu bước chọn A. So nguyên bit trên mọi thiết bị. | **Cao.** Đã đo lệch dữ liệu NaN ở FADD, FSUB và FMUL trên Vulkan 1. FDIV khớp trong ca đối chứng. Lệnh đọc từ như số nguyên có thể nhìn thấy khác biệt |
| F-CHECK · Vulkan, lớp kiểm tra Python | Bộ thử của Vulkan chấp nhận mọi NaN cho cộng, trừ, nhân nếu kết quả mong đợi là NaN. Bộ kiểm tra Python cũng có chỗ coi hai NaN bất kỳ bằng nhau | `vulkan.rs:560-561,665-683,700-702`, `synbit/agent.py:559-573,938-945`, `tests/test_agent.py:170-183`. Đối chứng chặt hơn tại `tests/test_auto_backend.py:41-52` so từng từ nhưng lấy kỳ vọng từ Python | Hai NaN khác bit không đạt hợp đồng. Không dùng phép thử chọn thiết bị làm bằng chứng đồng nhất. | **Cao.** Có thể bỏ lọt sai khác NaN dù kiểm tra hiện có báo đạt |
| F-DEN · Rust CPU, Vulkan | Chế độ giữ số dưới chuẩn phụ thuộc môi trường. CPU kiểm tra chế độ để chọn số luồng. Vulkan kiểm tra mẫu nếu không có cam kết giữ số dưới chuẩn | `cpu.rs:29,68-78`, `vulkan.rs:227-234,560-561,618-626,691-715`, `spirv.rs:1156-1166`, VK mục `DenormPreserve`. Ghi chú cũ tại `docs/PAPER_NOTES.md:37` | Nêu điều kiện môi trường bắt buộc hoặc yêu cầu chứng cứ riêng trên từng cấu hình thiếu bảo đảm | **Trung bình.** Mẫu hữu hạn không bao phủ mọi đầu vào. Có thể đổi kết quả số học hoặc nhánh dựa trên so sánh. Chưa đủ căn cứ kết luận lỗi thiết bị cụ thể từ mã |

<a id="memory"></a>

## Bộ nhớ, điều khiển và lỗi

Ở mục này, mỗi hàng nêu giả thuyết **I** và ca biên dùng để thử bác bỏ nó. Bốn cột mã **O** chỉ đến các nhánh xử lý chính ca đó tại `synbit/cpu_ref.py` và `rust/src/{cpu,ptx,spirv}.rs`. Chỗ có nhiều dải dòng cùng tệp được ngăn bằng dấu phẩy. Phản chứng và điều kiện còn thiếu nằm ở M1–M6 bên dưới.

**Nguồn đối chiếu.** Từng ký hiệu ở cột cuối trỏ đến các mục sau trong [NVIDIA PTX ISA 7.0](https://docs.nvidia.com/cuda/archive/11.0/parallel-thread-execution/index.html) và [Khronos SPIR-V Unified 1.6, revision 8](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html). Chỉ dùng các lệnh liên quan tới mô-đun 1.3 mà SynBit phát ra (`spirv.rs:1356`). Quy ước thanh ghi, chỉ số, ngân sách, mã lỗi, ưu tiên giữa nhiều lỗi và việc chép lại dữ liệu do SynBit quyết định.

| Mốc | PTX | SPIR-V |
|---|---|---|
| M-ID | §10, `%tid`, `%ntid`, `%ctaid` | §3.2.20 `GlobalInvocationId` |
| M-RW | §§9.7.5.2, 9.7.8.2, 9.7.8.7, 9.7.8.10, `setp`, `mov`, `ld`, `st` | §§3.2.6, 3.3.8, 3.3.15, `Workgroup`, `StorageBuffer`, `OpAccessChain`, `OpLoad`, `OpStore`, `OpUGreaterThanEqual` |
| M-J | §§9.7.5.2, 9.7.11.3, 9.7.11.6, `setp`, `bra`, `ret` | §§2.11, 3.3.15, 3.3.17, `OpIEqual`, `OpBranchConditional`, `OpSwitch`, `OpReturn` |
| M-A | §§8, 9.7.12.4–5, `atom`, `red` | §§2.8.1, 3.2.24, 3.2.26, 3.3.18, `OpAtomicIAdd`, `OpAtomicSMin/UMin/SMax/UMax` |
| M-B | §9.7.12.1 `bar`, `barrier` | §§3.2.24, 3.2.26, 3.3.20 `OpControlBarrier` |

**I.** Đầu vào là các từ 32 bit. Với luồng `t`, `r0=t`, tiếp theo là các tham số vô hướng theo thứ tự, phần còn lại bằng `00000000`. Chương trình bắt đầu ở lệnh 0 với ngân sách riêng của từng luồng. Không có opcode `INDEX`. Ghi đè `r0` thay đổi thanh ghi nhưng không đổi vị trí trả kết quả. **O.** `cpu_ref.py:104–114,192–194`, `cpu.rs:212–222,387`, `ptx.rs:41,50–58,159`, `spirv.rs:1244–1251,1293–1326,744–750` (M-ID, M-RW, M-J). Với các đợt chạy nối tiếp, hai đường GPU cộng thêm `base`. Chỉ luồng trong `count` thực hiện chương trình. Giả thiết mảng đầu vào tách rời, liên tục, đúng số lượng và kích thước biểu diễn được bằng `u32` (`synbit/rust_core.py:150–169`, `rust/src/lib.rs:369–397`, `cpu.rs:20–28`).

**O.** Số và loại toán hạng theo `rust/src/lib.rs:18–35`, `synbit/isa.py:63–75,85`. Phiên bản ghi tối thiểu cho từng lệnh riêng lẻ theo `rust/src/progfile.rs:22–43`. **I.** Gọi `i = r[b]` đọc như `u32` trước khi cập nhật, `v = r[d]`, `x` là từ cũ của ô đang xét. `E1` và `E2` được giải thích sau bảng. Dấu “—” nghĩa là lệnh không tự phát sinh hai lỗi này với chương trình đã qua kiểm tra.

| Lệnh · kiểu · bản | I · Kết quả dự kiến khi không có tranh chấp | Lỗi | O · Python | O · CPU Rust | O · PTX | O · SPIR-V | Mốc |
|---|---|---|---|---|---|---|---|
| 36 `LEN` · `rs-` · v2 | `r[d]` nhận số **phần tử** của mảng a. Mảng rỗng cho `00000000`. | — | cpu_ref.py:150–151 | cpu.rs:354 | ptx.rs:61–65,114 | spirv.rs:901,952–954,1318–1324 | M-RW |
| 37 `LOAD` · `rsr` · v2 | `r[d] ← A[a][i]`, giữ cả payload `7fc01234`. Nếu d=b, dùng i cũ. | E1 | cpu_ref.py:152–157 | cpu.rs:355–361 | ptx.rs:118–120,128 | spirv.rs:902–911 | M-RW |
| 38 `STORE` · `rsr` · v2 | `A[a][i] ← v`, giữ cả `80000000`. Không đổi d. | E1 | cpu_ref.py:152–159 | cpu.rs:355–365,373–374 | ptx.rs:118–121,128 | spirv.rs:902–915 | M-RW |
| 39 `JMP` · `-tt` · v2 | Luôn nhảy đến `a + 256 b`. Nhảy đến chính lệnh đang chạy cũng tính phí. | E2 | cpu_ref.py:184–191 | cpu.rs:377–385 | ptx.rs:130–136 | spirv.rs:965–985,1065–1093 | M-J |
| 40 `JZ` · `rtt` · v2 | Chỉ nhảy tới cùng cách tính đích khi v = `00000000`. `80000000` (bit của −0.0) đi tiếp và không mất phí. | E2 | cpu_ref.py:184–191 | cpu.rs:377–385 | ptx.rs:130–136 | spirv.rs:737–742,965–1000,1065–1093 | M-J |
| 41 `RET` · `r--` · v2 | `out[t] ← v` nguyên 32 bit rồi kết thúc luồng. Ngay cả với `returns="none"` vẫn ghi ở tầng ISA. | — | cpu_ref.py:192–194 | cpu.rs:220–221,239–241,387 | ptx.rs:159 | spirv.rs:695–705,744–750,964,1095 | M-J, M-RW |
| 42 `ATOMIC_ADD` · `rsr` · v3 | Ghi 32 bit thấp của x+v. `ffffffff + 1 → 00000000`, `7fffffff + 1 → 80000000`. | E1 | cpu_ref.py:152–163 | cpu.rs:355–366,373–374 | ptx.rs:118–128 | spirv.rs:902–926 | M-A, M-RW |
| 43 `ATOMIC_MIN` · `rsr` · v3 | Với x=`80000000`, v=`00000001`, ghi `80000000` nếu i32, `00000001` nếu u32. | E1 | cpu_ref.py:152–155,160–167 | cpu.rs:355–359,363–374 | ptx.rs:118–128 | spirv.rs:902–926 | M-A, M-RW |
| 44 `ATOMIC_MAX` · `rsr` · v3 | Với cùng x,v ghi `00000001` nếu i32, `80000000` nếu u32. Hai từ bằng nhau giữ nguyên. | E1 | cpu_ref.py:152–155,160–167 | cpu.rs:355–359,363–374 | ptx.rs:118–128 | spirv.rs:902–926 | M-A, M-RW |
| 46 `SLOAD` · `rhr` · v5 | Đọc `H[a][i]` của nhóm vào d. Ô chưa ghi cho `00000000`, kể cả ở nhóm cuối. | E1 | cpu_ref.py:117–120,170–176 | cpu.rs:230–235,388–395 | ptx.rs:42–48,138–145 | spirv.rs:931–943,1271–1291 | M-RW, M-B |
| 47 `SSTORE` · `rhr` · v5 | Ghi v nguyên bit vào `H[a][i]`, không đổi d. Ô cuối mảng không tràn sang mảng kế. | E1 | cpu_ref.py:170–178 | cpu.rs:388–399 | ptx.rs:138–145 | spirv.rs:931–947 | M-RW |
| 48 `BARRIER` · `---` · v5 | Chờ các luồng còn chạy của **cùng nhóm** đến lần chờ tiếp theo. Giữ thanh ghi và ngân sách, tiếp tục tại pc+1. | — | cpu_ref.py:117–127,181–183 | cpu.rs:232–245,280–282,401 | ptx.rs:25–36,157–167 | spirv.rs:695–705,1096–1100,1121–1141 | M-B |

### Ca biên và cách thử bác bỏ

- **E1 · I.** Với mọi hàng E1, chỉ số bằng độ dài hoặc `ffffffff` đều chặn cả đọc và ghi. Mảng rỗng không có chỉ số hợp lệ. Mảng dùng chung so với kích thước **riêng** trước khi cộng độ dời. Không có giá trị thay thế do lệnh trả về. **O.** Nhánh kiểm tra cho từng lệnh ở bảng, cùng `cpu_ref.py:11–23,154–155,173–174`, `cpu.rs:356–359,389–392`, `ptx.rs:128,145,170`, `spirv.rs:159–161,708–725,903–906,932–936` (M-RW, M-A). Python báo `Fault` kèm luồng và pc. Rust CPU trả lỗi có pc. GPU ghi `00000001` theo phép lấy lớn nhất rồi kết thúc luồng lỗi.
- **E2 · I.** Chỉ thu phí khi nhảy thật sự tới đích ≤ pc hiện tại, kể cả tự nhảy. Với ngân sách B, lần thứ B+1 gây `loop budget exhausted`. B=0 vẫn cho nhảy tiến hoặc bỏ qua nhánh lùi. **O.** `cpu_ref.py:184–191` trừ rồi xét âm, `cpu.rs:377–385` dùng `checked_sub`, `ptx.rs:51,130–136,170` và `spirv.rs:727–735,965–985,1065–1093,1325–1326` xét 0 trước khi trừ. GPU dùng mã `00000002` (M-J, M-A). Giới hạn B là `7fffffff` theo `synbit/isa.py:179–180` và `rust/src/lib.rs:129–132`. Ở mã Vulkan có cấu trúc, cần kiểm tra cả cách nhận ra nhánh lùi thành `Continue` tại `rust/src/structure.rs:30–40,86–105`. Các dạng khác có thể đi qua `switch` (`spirv.rs:1333–1344`).
- **Phản chứng lịch sử · O.** `docs/PAPER_NOTES.md:39` ghi lỗi giả E2 trên ptxas 610.88 với vòng lặp có nhiều lối vào và luồng rẽ nhánh. `tests/test_rust_core.py:155–174` lưu trường hợp kiểm tra. `rust/src/gpu.rs:177–190` đặt mức tối ưu JIT 0 khi `structure(p)` trả `None`. **I.** Câu lệnh PTX đúng theo M-J chưa đủ để kết luận mã máy của mọi phiên bản driver đúng.
- **Nguyên tử · I.** Với 42–44, d là nguồn và không nhận giá trị cũ. Mảng f32 bị từ chối trước khi chạy, không phải E1. **O.** `synbit/isa.py:196–197`, `rust/src/lib.rs:157–159`, `synbit/compiler.py:370–384`. `cpu_ref.py:112–127,160–167` cập nhật tuần tự. `cpu.rs:80–94,190–199,355–375` dùng đọc rồi ghi riêng, chỉ chia cho nhiều nhân khi từng luồng truy cập mảng có ghi tại chính chỉ số của mình. `ptx.rs:122–128` dùng `red.global` mặc định phạm vi GPU. `spirv.rs:125–129,153,917–926` dùng phạm vi Device, ngữ nghĩa 0 và bỏ kết quả cũ của lệnh nguyên tử (M-A). **I.** Cộng modulo hoặc lấy cùng một loại cực trị từ các toán hạng cố định không phụ thuộc thứ tự. M3 bác bỏ suy rộng này sang mọi cách phối hợp lệnh. Với `LOAD` rồi `STORE` thường từ nhiều luồng, nguy cơ mất cập nhật đã được ghi tại `docs/PAPER_NOTES.md:41` (M-RW, M-A).
- **Nhóm · I.** Khi có vùng dùng chung hoặc lệnh 46–48, nhóm của t là `t // 256`. Với n=257, luồng 256 thuộc nhóm mới có một thành viên hữu hiệu. Hai luồng ở hai nhóm không thể dùng `BARRIER` để đợi nhau. **O.** `synbit/isa.py:16–21,146–148`, `rust/src/lib.rs:36–41,61–76`, `cpu_ref.py:117–127`, `cpu.rs:227–246`, `rust/src/gpu.rs:162–174`, `ptx.rs:42–50,157–167`, `rust/src/vulkan.rs:1472,1501–1507`, `spirv.rs:35–43,1252–1305` (M-B). Python và Rust CPU loại luồng đã trả về, không so pc của các điểm chờ. PTX cho luồng dư thoát sau khi khởi tạo. SPIR-V vẫn cho luồng dư, đã xong hoặc lỗi dự rào vật lý với pc=`ffffffff`. Hai rào quanh việc đọc số luồng còn lại dùng phạm vi Workgroup, mặt nạ `0148` gồm AcquireRelease, UniformMemory và WorkgroupMemory (`spirv.rs:153–156,695–705,1046–1058,1119–1142`). **I.** Nhờ vậy các điểm chờ ở các nhánh khác nhau có thể dùng chung một lần đồng bộ. M4 và M5 giới hạn suy rộng sang mọi thiết bị.

### Discrepancies · Bộ nhớ và điều khiển

M1, M2 và M6 có kết quả đo ở đầu tài liệu. M3–M5 là suy luận từ mã. M1, M2, M6 áp dụng hợp đồng đã duyệt.

| Mã và backend | I · Hành vi đem thử | O · Bằng chứng trong mã và chuẩn áp dụng | I · Đánh giá | I · Tác động |
|---|---|---|---|---|
| M1 · Python, CPU Rust so với CUDA, Vulkan | Giả thuyết cùng loại lỗi khi có cả E1 lẫn E2 bị bác bỏ. CPU dừng ở lỗi đầu theo thứ tự chạy. GPU lấy mã lớn nhất trong cùng từ trạng thái. | cpu_ref.py:112–115,154–155,187–190. cpu.rs:36–46,155–162,355–359,377–381. ptx.rs:170, gpu.rs:221–245,400–405. spirv.rs:708–714, vulkan.rs:1373–1381,1427–1428. M-A. | Chọn tid nhỏ nhất, giữ loại lỗi và pc của luồng đó. | **Cao.** Đã đo được hai loại lỗi khác nhau. CUDA đồng bộ đặt lại trạng thái mỗi đợt nên không mặc định lấy lớn nhất của mọi đợt. |
| M2 · Python, CPU Rust so với CUDA, Vulkan qua `rust_core.run` | Giả thuyết cùng nội dung mảng sau lỗi bị bác bỏ. CPU có thể ghi trực tiếp trước lỗi. CUDA và Vulkan kiểm lỗi trước khi chép về. | cpu_ref.py:152–159. cpu.rs:25,41–46,179–188,355–375. gpu.rs:241–245,333–339. lib.rs:319–336,406–412. vulkan.rs:1322–1333,1372–1388. synbit/rust_core.py:163–185. M-RW. | Phải hoàn tác toàn bộ mảng phía máy chủ. | **Trung bình.** Kết quả lần chạy lại có thể khác nếu dùng chính mảng đó. Mảng sao chép tạm có thể che khác biệt. |
| M3 · Cả bốn đường | Với ô u32 ban đầu 5, hai luồng cùng nhóm, một luồng cộng 3 và một luồng lấy min với 6, không có rào ở giữa. Hai thứ tự cho `00000006` hoặc `00000008`. | Dòng 42–43, M-A. synbit/races.py:32–37 bỏ qua cả cặp nguyên tử khác loại. CPU tuần tự khi tranh cùng ô, GPU không ấn định thứ tự theo t. | Giới hạn tổ hợp phép cập nhật, quy định thứ tự, hoặc công bố nhiều kết quả khả dĩ. | **Cao.** Từng lượt cập nhật đều nguyên tử vẫn chưa bảo đảm một chuỗi bit duy nhất. |
| M4 · PTX trước sm_70 | Luồng trong cùng warp tới hai điểm chờ từ hai nhánh. CPU và SPIR-V gom theo lượt. PTX cũ gom chung nhãn nhưng cần chứng minh các luồng chưa thoát cùng hội tụ. | Dòng 48, M-B. ptx.rs:25–36,157–168 dùng `bar.sync` tại `wait_group` cho đích cũ, `barrier.sync` cho đích mới. docs/SHARED.md:18–23. | Đòi nhánh hội tụ hoặc xác minh riêng đường dịch cho đích cũ. | **Chưa rõ.** Cùng nhãn là bằng chứng thuận, chưa có kết quả chạy đích cũ để kết luận lỗi. |
| M5 · Vulkan | Khai báo đủ 4096 từ kèm rào. CPU và PTX không cấp thêm bộ đếm trong vùng đó. SPIR-V cần 4097 từ, vượt giới hạn thiết bị nếu chỉ có 16384 byte. | lib.rs:121–128, cpu_ref.py:119, cpu.rs:231–234, ptx.rs:37–39,157–158, spirv.rs:16–22,1192–1203, vulkan.rs:329–342. M-B. | Phân biệt chương trình hợp lệ với khả năng thiết bị hoặc công bố giới hạn chung có tính bộ đếm. | **Trung bình.** Từ chối trước khi chạy trên thiết bị như vậy, không phải E1/E2. |
| M6 · SPIR-V | Giả thuyết một bảng nhảy luôn đủ bị bác bỏ. Với 32767 đầu khối, kích thước lệnh vượt trường 16 bit. | lib.rs:103–107,133–164. spirv.rs:163–165,292–294,1024–1054,1129,1333–1334. SPIR-V §§2.17, 3.3, 3.3.17. Các đường còn lại xem dòng 41, 48. | Phải trả lỗi trước khi phát mã quá giới hạn. | **Cao.** Đã đo được trường độ dài sai trước cả khi chạy. |

**M1 · I.** Dùng n=2, `A=[0]`, hai thanh ghi, B=0, lần lượt `JZ r0 → 2`, `JMP → 1`, `LEN r1,A`, `LOAD r1,A,r1`, `RET r1`. Luồng 0 tới pc=3 với chỉ số 1 bằng độ dài, gây E1. Luồng 1 tự nhảy ở pc=1, gây E2 nếu được chạy. Cả hai luồng nằm trong một đợt. Cách gom lỗi, không phải bản thân phép so sánh chỉ số, phân biệt hai dự đoán.

**M2 · I.** Dùng n=1, `A=[0]` tách rời và liên tục, lần lượt `CONST r1=1`, `STORE r1,A,r0`, `LOAD r1,A,r1`, `RET r1`. Lỗi E1 ở pc=2 xảy ra sau khi ghi thành công vào A[0]. So sánh **mảng bên gọi** ngay khi nhận lỗi, tránh lẫn với bộ nhớ còn trên GPU.

**M6 · I.** Với một thanh ghi, 32766 lệnh `BARRIER` nối tiếp rồi `RET r0`, mã dài 32767 lệnh và kết thúc hợp lệ. Python, Rust CPU và PTX không dùng bảng `OpSwitch` này (dòng 41, 48). Bộ dịch Vulkan đi qua `phases`, tạo một đầu khối cho pc=0 và mọi pc sau rào. Mỗi cặp hằng 32 bit và nhãn chiếm hai từ. Cần `3 + 2 × 32767 = 65537` từ. Dịch trái 16 bit trên `u32` chỉ giữ `1` cho độ dài, dưới mức tối thiểu 3 của lệnh. Với 32766 cặp, 65535 từ còn vừa trường này. Mốc 16383 cặp ở §2.17 chỉ là mức tối thiểu phải hỗ trợ. Không suy ra một driver cụ thể sẽ làm gì với mô-đun lỗi.

<a id="extra"></a>

## Các đường chạy có thể bị bỏ sót khi chỉ nhìn tên thiết bị

**O** • `synbit/rust_core.py:140-175,180-185` thử ISPC khi gọi `run(..., backend="cpu")` nhưng bỏ qua khi dùng `run_timed`. Mã chọn đường chạy ở `rust/src/auto.rs:45-57,105-144` ưu tiên tìm CUDA trước Vulkan, có thể dùng CPU khi không có card, đầu ra rỗng hoặc gặp lỗi CUDA 2. Nó chỉ cân nhắc đổi theo thời gian cho chương trình độc lập, không có lệnh nguyên tử và không chạy theo nhóm. **I** • Hai lần gọi với tên `auto` không chứng minh đã thử hai backend. Kết quả CPU cũng chưa đủ để nói đã chạy ISPC.

**O** • `synbit/ispc_cpu.py:39-58,81-87,127-143,185-204,253-289` kiểm tra AVX2, trình dịch, trình liên kết, môi trường số thực, số luồng từ 1024 đến `0x7fff0000`, mỗi mảng tối đa 2²⁹ từ, luồng độc lập và khả năng dựng lại cấu trúc rẽ nhánh. Có thể tắt bằng `SYNBIT_CPU_ISPC=0`. Cờ biên dịch có `--opt=disable-fma` (`synbit/ispc_translate.py:19-22`). Nếu ISPC báo lỗi khi chạy, mã khôi phục mảng đã ghi, tăng `stats["faulted"]` và trả `None` để Rust chạy lại. Chỉ nhánh trả kết quả ISPC tăng `stats["ran"]`.

**O** • Trong `synbit/backends.py:227-255`, `Runner` mặc định dùng PTX của Rust. Hai chế độ chọn thêm `interp` và `native` cùng lấy các biểu thức từ `synbit/isa.py:26-86` qua `synbit/backends.py:93-121,153-182`. Chúng dùng NVRTC với `--fmad=false` (`synbit/cuda.py:189-210`). **I** • Hai chế độ khớp nhau vẫn có thể do dùng chung một biểu thức sai.

### Đối chiếu bổ sung theo lệnh

Mỗi hàng thử cùng giả thuyết bit và lỗi của các bảng chính. **I** là dự đoán và giới hạn suy luận. **O** là mã đọc được. Trong hai cột bằng chứng, `T` = `synbit/ispc_translate.py`, `A` = `synbit/isa.py`, `B` = `synbit/backends.py`. Các số sau dấu `:` là dòng trong tệp. Trong D1 chưa chạy ISPC hoặc hai chế độ CUDA C++ này.

| Lệnh và giả thuyết I | ISPC • O | CUDA C++ • O (interp và native) | Căn cứ ngoài và điểm có thể bác bỏ • I |
|---|---|---|---|
| NOP, CONST, MOV, LEN, RET giữ nguyên từ hoặc độ dài, kể cả bit NaN khi sao chép | T:54-63,317,399-402,427-441 | A:27-29,63, B:34-43,97-98,114-119,147-160,176-181 | Quy ước SynBit. Đường sao chép dùng số nguyên, không đi qua phép toán thực. |
| ADD, SUB, MUL giữ 32 bit thấp khi tràn | T:275,317,427-435 dùng `u32` | A:30-32,89, B:34,147 dùng `u32` | Số không dấu lấy theo môđun, xem IS và CPP17 [basic.fundamental]. Không cần giả thiết tràn có dấu tự quay vòng. |
| IDIV, IMOD chia xuống và dư cùng dấu mẫu nếu khác 0. Chia 0 → cả hai bằng 0, `INT_MIN / -1` → `80000000`, dư 0 | T:279-293,318,395-398 thay mẫu đặc biệt bằng 1 trước khi chia, chỉnh thương và dư | A:33-34,92-106 xét 0 và −1 trước, trừ không dấu khi đổi dấu | CPP17 [expr.mul], IS. Dùng nguyên phép chia cắt về 0 sẽ sai cho −3 và 2. Quy tắc ngoại lệ do SynBit đặt. |
| UDIV, UMOD trả 0 với mẫu 0 | T:294-295,318-319 thay mẫu bằng 1 rồi chọn 0 | A:35-36 chỉ chia khi mẫu khác 0 | CPP17 [expr.mul], IS. Chính nhánh bảo vệ quyết định kết quả. |
| EQ, NE, ILT, ILE, ULT, ULE, NOT cho 0 hoặc 1. AND, OR, XOR giữ phép theo bit | T:306,321-322,325,327 | A:41-46,51-53,57 | IS, CPP17 [expr.eq], [expr.rel], [expr.bit.and], [expr.xor], [expr.or], [conv.integral]. `ffffffff` nhỏ hơn 0 chỉ khi đọc là −1. |
| SHL, SHR, SAR dịch 32 như 0, 33 như 1. SAR giữ dấu | T:326 lấy 5 bit thấp và ép trái về `int32` cho SAR | A:54-56 cùng mặt nạ và ép kiểu | IS, CPP17 [expr.shift], [conv.integral]. C++17 riêng lẻ để việc dịch phải số âm và ép ngoài miền sang số có dấu cho trình dịch quyết định. Không suy ra cam kết mọi trình dịch từ phép ép kiểu. |
| POPC đếm cả bit dấu. DP4A nhân bốn cặp byte có dấu, cộng từ 0 | T:307-311,330 dùng `popcnt` và dịch phải có dấu | A:76-77,118-127 dùng `__popc`, khi `__CUDA_ARCH__ >= 610` dùng `dp4a.s32.s32`, nhánh khác ép `signed char` | IS, [CUDA Math API « __popc »](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html), [PTX ISA « dp4a »](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-dp4a). Nhánh ép byte cần kiểm chứng khi bit cao là 1 theo CPP17 [conv.integral]. |
| FADD, FSUB, FMUL, FDIV theo binary32, giữ số dưới chuẩn và dấu 0 theo phép tính, NaN → `7fffffff` cả khi vô cực triệt tiêu hoặc 0/0 | T:277-278,302-303,320 thay mọi mẫu có trị tuyệt đối theo bit lớn hơn `7f800000` | A:37-40,89-91 lấy thẳng bit kết quả | FP, NV, IS. Mã CUDA này không ép về mẫu NaN duy nhất. Cờ tắt FMA không buộc phần dữ liệu NaN. Việc thử số nhỏ ở `synbit/ispc_cpu.py:81-87` cũng chưa chứng minh từng phép. |
| FEQ, FNE, FLT, FLE xem ±0 bằng nhau. Gặp NaN chỉ FNE đúng. FNEG đảo đúng bit 31 cả với NaN | T:306,323-324,327 | A:47-50,58 | FP, IS. Phép đảo dùng XOR nguyên. T:272-273 mô tả một lần trình dịch bỏ so sánh với chính nó sau phép tính. Chưa có bằng chứng ở đây về sai lệch FNE hiện tại. |
| I2F, U2F làm tròn gần nhất, hòa chọn chẵn. F2I, F2U cắt về 0 trong miền, ngoài miền, NaN và vô cực trả 0 | T:296-301,328-329 thay đầu vào không hợp lệ bằng 0 | A:59-62,107-109,115-117 chỉ ép trong miền | FP, IS, CPP17 [conv.fpint]. Quy tắc trả 0 đến từ bộ lọc. Phép ép số nguyên không biểu diễn chính xác sang float trong C++17 riêng lẻ chưa bảo đảm cách xử lý điểm giữa. |
| SQRT số âm khác −0 hoặc NaN → `7fc00000`, giữ −0 và +∞ | T:304-305,329 kiểm tra bit sau `sqrt` | A:72,110-114 thử `s != s` sau `__fsqrt_rn` | [CUDA Math API « __fsqrt_rn »](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SINGLE.html), IS. `tests/test_ispc_cpu.py:231-247` có ca nhóm cuối thiếu làn và số dưới chuẩn. Đó là mã kiểm thử, chưa phải kết quả chạy. |
| LOAD, STORE kiểm tra trước truy cập. ATOMIC_ADD cộng theo môđun, ATOMIC_MIN, ATOMIC_MAX theo dấu của mảng | T:405-425 dùng đọc và ghi thường. `synbit/ispc_cpu.py:49-58,193` chỉ cho phép truy cập mảng có ghi qua chỉ số luồng còn nguyên | B:52-64,105-109,161-170 kiểm tra biên và dùng hàm nguyên tử đúng kiểu | CG §7.14.1.1, §7.14.1.4–5. Điều kiện độc lập loại trường hợp nhiều luồng tranh một ô ở ISPC. Không dùng nhánh này làm bằng chứng cho tính nguyên tử khi có tranh chấp. |
| SLOAD, SSTORE kiểm tra biên vùng chung ban đầu bằng 0. BARRIER đợi luồng còn sống | Loại khỏi ISPC qua A:84,146-148 và `synbit/ispc_cpu.py:192-194` | B:67-104,133-146,151-167,184-188 dùng `__syncthreads_or`, cả luồng hết việc vẫn dự điểm chờ vật lý | CG §7.6. Cần phân biệt luồng tham gia đồng bộ vật lý với luồng còn lệnh để thực hiện. |
| JMP, JZ tính ngân sách khi nhảy lùi hoặc tại chỗ. Quá biên và hết ngân sách là hai lỗi khác nhau | T:34-91,375-386,409-415,442-479 dùng ngân sách chung và một cờ lỗi, sau đó có thể chạy lại bằng Rust | B:100-115,161-185,331-353 dùng ngân sách riêng và `atomicMax` trên mã 1, 2. Khi có lỗi, `Runner.run` ném ngoại lệ trước bước sao chép mảng về | IS, CG §7.14.1.5. Cờ nội bộ ISPC không xác định loại lỗi cuối. Khi cả hai lỗi cùng được CUDA ghi nhận, mã cuối là 2 dù lỗi nào xảy ra trước. |

### Nguồn cho các đường chạy bổ sung

- **IS** • [Intel ISPC User’s Guide](https://ispc.github.io/ispc.html), các mục *Basic Types and Type Qualifiers*, *Signed and Unsigned Integer Types*, *Bit Operations*, *Transcendental Functions*, *Control Flow Within A Gang*, *Uniform Data* và cờ `disable-fma`. Hướng dẫn mô tả ngôn ngữ và thư viện. Bit do SynBit tự chọn vẫn cần đối chiếu với mã.
- **CPP17** • [Bản thảo C++17 N4659 của WG21](https://www.open-std.org/jtc1/sc22/wg21/docs/papers/2017/n4659.pdf), theo tên điều khoản trong bảng. **NV** • [NVRTC, mục tùy chọn biên dịch và §4.9](https://docs.nvidia.com/cuda/nvrtc/index.html), gồm `--ftz`, `--prec-div`, `--prec-sqrt`, `--fmad` và ngôn ngữ mặc định. Đây là mốc so sánh, chưa xác định phiên bản NVRTC thực thi.
- **FP** • [CUDA Programming Guide §5.6.1.2–3, §5.6.3–4](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html) và [CUDA Math API, ép kiểu theo bit](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__CAST.html). **CG** • [CUDA C++ Programming Guide 12.6.3](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-c-programming-guide/index.html).

## Discrepancies · Đối chiếu độc lập D2

**O ·** [Bộ sinh](../tests/gen_isa_vectors.py) ghi 70 ca trong [dữ liệu chuẩn](../tests/isa_vectors.json). Chỉ số phần tử bắt đầu từ 0. [Bộ kiểm tra](../tests/test_isa_conformance.py) so nguyên từ và từng trường lỗi, giữ trường thiếu ở giá trị null. Mẫu mong đợi giữ nguyên theo hợp đồng đã duyệt.

| Mã | O · Bằng chứng | I · Phân loại theo hợp đồng |
|---|---|---|
| I-DIV | `idiv` trên Intel UHD Vulkan lệch ở 5, 7, 9, 11, 12, 13, 15, 18, 25, 27, 30. Ví dụ −7 chia 3 cần `fffffffd`, nhận `aaaaaaac`. `imod` khớp. Xem hàng 6–7 và `spirv.rs:775-807`. | Cao. Sai thương có dấu. Chưa xác định nguyên nhân. Tách khỏi giả thuyết I-REM của PTX. |
| M1-BARRIER | `fault_deferred_low_tid` cần E1, pc 4, tid 0. Cả tám đường báo E2. Python và ba chế độ Runner báo pc 1, tid 1. Xem `cpu_ref.py:117-127,181-190`, `cpu.rs:232-245,377-385`, `synbit/diagnostics.py:100-115,158-185`. | Cao. Ưu tiên sai khi lỗi của luồng nhỏ nhất đến sau rào. Thông tin do Runner dựng lại bằng Python không phải đo vị trí độc lập trên GPU. |
| M1-META | Cả 14 ca lỗi thiếu tid qua binding Rust. CPU thiếu pc khi hết ngân sách, CUDA và Vulkan thiếu pc trong cả 14 ca. Xem `cpu.rs:355-359,377-382`, `ptx.rs:170`, `spirv.rs:708-714`, `synbit/rust_core.py:26-34,67-77`. | Cao. Không đáp ứng đầy đủ hợp đồng chẩn đoán ngay cả khi loại lỗi đúng. |
| M2 | `fault_write_bounds`, `fault_write_budget`, `fault_atomic_bounds` để lại thay đổi trên Python và Rust CPU. Ca ngân sách đổi cả hai mảng. | Cao. Vi phạm hoàn tác trong cả ghi thường và nguyên tử. |
| F-NAN | Intel UHD Vulkan lệch 8/38 phần tử trên mỗi phép cộng, trừ, nhân và ba ca hằng. FDIV khớp. | Cao. Cùng lỗi sinh mã đã xác nhận sau D1. |

## Discrepancies · D3 và D4

**O ·** [D3](PAPER_NOTES.md) ghi 27 từ sai F-NAN trên Lavapipe với FADD, FSUB, FMUL. FDIV và IDIV khớp các vector đã thử. Sáu ca F-NAN trong [kiểm thử](../tests/test_isa_conformance.py) giữ nguyên so sánh và chỉ đánh dấu expectedFailure cho đúng thiết bị, vị trí và mẫu lệch đã ghi. D4 tái hiện M1-META, M1-BARRIER và M2 trên CPU, xem [số đo](VERIFY_REPORT.md#d4). **I ·** Các lỗi này giữ mức cao như D2. Không thể xác nhận tid nội bộ của Rust khi giao diện không trả trường đó.
