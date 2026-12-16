# Tệp cột tự mô tả (`synbit/columns.py`, định dạng "SBCL" v2)

Ngày đo: 15/12/2026. Máy: Windows 11, RTX 4070 (driver 610.88), Python 3.12.12 (`.venv-duel`), NumPy 2.5.5. Tệp nằm sẵn trong bộ đệm của hệ điều hành (đã đọc một lần trước khi đo); **chưa đo trường hợp tệp lạnh trên đĩa**. Mỗi số là trung vị của 7 lần, một lần chạy. Hạt giống dữ liệu: 2026.

## Vì sao có định dạng này

Phép đo ở `results/loop_to_matrix.md` cho thấy phần chậm khi đưa bảng lên card là **đọc chữ** (JSON/CSV), không phải chép lên card. Cột thô nhanh nhất nhưng không tự mô tả: mất tên cột, kiểu, số dòng, và không biết dòng nào thiếu. Arrow tự mô tả nhưng kéo theo thư viện lớn. SBCL là phần giữa: cột thô + tiêu đề nhỏ có tổng kiểm.

## Cấu trúc tệp

- Tiêu đề: số nhận dạng, phiên bản (2), độ dài tiêu đề, số cột, số dòng, số dòng mỗi khúc min/max (`zone_rows`, 0 = không có); mỗi cột có tên, kiểu (`i32`/`u32`/`f32`), có bit hiện diện hay không, vị trí dữ liệu, vị trí bit hiện diện, tổng kiểm CRC32 của dữ liệu và của bit hiện diện, vị trí và CRC32 của phần min/max. Cả tiêu đề có CRC32.
- **Min/max theo khúc (phiên bản 2).** Ngay sau tiêu đề (căn 8 byte), một khối chứa, cho từng cột và từng khúc `zone_rows` dòng (mặc định 65.536), hai từ cùng kiểu cột: nhỏ nhất và lớn nhất của các dòng **có mặt**. Khúc không có dòng nào có mặt ghi (lớn nhất, nhỏ nhất) nên nhỏ nhất > lớn nhất, nghĩa là rỗng; khúc `f32` có NaN ghi (-inf, +inf) nên không bao giờ bị bỏ qua; `-0.0` ghi thành `+0.0` để hai bên ghi giống từng byte. Chỉ đúng cho so sánh `<, <=, >, >=, ==`, không đúng cho `!=` hay kiểm NaN. `Table.chunk_bounds(tên, số_dòng_khúc)` trả (thấp, cao); khi số dòng khúc là bội của `zone_rows` thì chính xác, nếu không thì trả khoảng rộng hơn (không bao giờ hẹp hơn) nên bỏ qua khúc vẫn an toàn; tệp không có min/max (phiên bản 1, hoặc `zone_rows=0`) trả `None`. CRC của khối min/max được kiểm ở lần dùng đầu và trong `verify()`: min/max hỏng bị từ chối, không bị dùng để bỏ qua dữ liệu. Phiên bản 1 vẫn đọc được (`tests/data/sample_v1.sbcl`).
- Dữ liệu mỗi cột bắt đầu ở địa chỉ chia hết cho 4096, nên đọc thẳng lên card (kể cả đọc trực tiếp không qua bộ đệm) không phải chép lại.
- Bit hiện diện (giá trị thiếu): 1 bit mỗi dòng, bit thấp trước, 1 = có. Giá trị thiếu được ghi là 0 để tệp giống nhau từng byte khi ghi lại.
- Ghi bằng tệp tạm rồi `os.replace`: ghi lỗi giữa chừng không làm mất tệp cũ. Không gọi `fsync`, nên mất điện đúng lúc ghi chưa được bảo đảm.
- Tệp hỏng (cụt, sai số nhận dạng, phiên bản mới hơn, lệch một bit trong tiêu đề) bị từ chối với `ColumnsError`; hỏng trong dữ liệu chỉ phát hiện khi gọi `verify()`.

## Truy cập ngẫu nhiên

Mỗi cột là một dải byte liên tục, nên dòng `i` nằm đúng ở `dữ liệu + 4*i`: không cần chỉ mục. Một khoảng dòng `start:stop` là đúng một dải byte mỗi cột (`to_gpu(reader, tên, start, stop)`); bit hiện diện của khoảng dòng cần `start` chia hết cho 32.

Đo `column_random_access.py`: lấy k dòng ngẫu nhiên từ một cột N dòng (đơn vị ms):

| N | k | CPU mmap | CPU seek+read từng dòng | chép cả cột lên card + gom | cột đã nằm trên card, chỉ gom |
|---|---|---|---|---|---|
| 1.048.576 | 1 | 0,003 | 0,003 | 2,2 | 0,034 |
| | 100 | 0,003 | 0,23 | 2,3 | 0,038 |
| | 10.000 | 0,025 | 28,9 | 2,0 | 0,03–1,0 (nhiễu) |
| | 1.000.000 | 4,7 | — | 4,7 | 0,07 |
| 16.777.216 | 1 | 0,003 | 0,002 | 20,2 | 0,051 |
| | 100 | 0,003 | 0,51 | 19,8 | 0,044 |
| | 10.000 | 0,036 | 34,8 | 15,8 | 0,034 |
| | 1.000.000 | 12,9 | — | 18,3 | 0,29 |

Kết luận:
- **Dữ liệu còn ở tệp/RAM, lấy ít dòng: dùng CPU mmap.** Nhanh nhất ở mọi k đã đo (kể cả 1 triệu dòng trong cột 16 triệu: 12,9 ms so với 18,3 ms khi phải chép cả cột lên card). Đọc từng dòng bằng seek+read chậm hơn mmap hàng nghìn lần ở k=10.000.
- **Cột đã nằm trên card: gom bằng nhân GPU** (0,03–0,3 ms). Chỉ đáng khi cột được dùng lại nhiều lần; chép cả cột lên card mỗi lần để gom vài dòng là lỗ.
- Hạn chế: số "chỉ gom" ở k=10.000, N=1M dao động 0,03–1,0 ms giữa các lần chạy (nhiễu, chưa tìm nguyên nhân). k=1 trên GPU ~0,04–0,05 ms là phí gọi nhân, không phải phí gom.
- Không đo: tệp lạnh trên đĩa (khi đó mỗi dòng ngẫu nhiên có thể là một lần đọc đĩa, kết quả khác hẳn), đọc ngẫu nhiên có sắp xếp chỉ số trước, đọc trực tiếp (`direct=True`) từng dải nhỏ.

## Đưa cả bảng lên card / đọc bằng CPU

Đo `columns_load.py`, bảng 3 cột (i32, u32, f32), cùng dữ liệu với `format_load.py`:

| dòng | tệp | mở+đóng | kiểm tra tổng kiểm | CPU: mở + cộng 3 cột | card: mở + đưa 3 cột lên |
|---|---|---|---|---|---|
| 65.536 | 0,8 MB | 0,07 ms | 0,46 ms | 0,34 ms | 0,65 ms |
| 1.048.576 | 12,6 MB | 0,07 ms | 7,3 ms | 12,5 ms | 4,9 ms |
| 16.777.216 | 201 MB | 0,20 ms | 199 ms | 377 ms | 73,8 ms |

- 1.048.576 dòng: 4,9 ms, thấp hơn "cột thô qua FileReader" 5,9–6,4 ms ở `results/loop_to_matrix.md` (mỗi cột một lần đọc song song, địa chỉ đã căn hàng) và thấp hơn Arrow IPC 27 ms, JSON 786–1.318 ms. Mọi cột trên card khớp từng bit với dữ liệu gốc (kiểm bằng `assert` trong script).
- Mở tệp chỉ đọc tiêu đề (0,07–0,2 ms), không phụ thuộc số dòng. Tổng kiểm cả tệp ~1 GB/s: đủ nhanh để kiểm một lần khi nhận tệp, không nên kiểm mỗi lần mở.
- Cộng 3 cột bằng CPU (chuyển sang float64 để cộng) chủ yếu đo phép cộng, không phải IO; ghi để thấy CPU đọc được ngay trên vùng mmap, không chép.
- Ghi 16,7 triệu dòng mất 3,4 s (có tính CRC; chưa phân tích phần nào chậm, chưa tối ưu đường ghi).

## Dùng tệp cột ở streaming, máy khách và máy chủ (2026-12-15)

Trước đó thư viện chỉ chạy một mình. Giờ ba nơi dùng được tệp cột:

- **Streaming (Python)**: `streaming.reduce/count/collect(flow, columns.ColumnRef(đường_dẫn, "tên_cột"), ...)` đọc từng khúc thẳng từ tệp, kể cả `direct=True` lên card và `ahead` > 0. `ColumnRef.open()` trả về `Table.dense_map`, một vùng mmap chỉ đọc nên đường đọc tệp `.npy` hiện có dùng lại nguyên. Cột có dòng thiếu bị từ chối (`BlockError`), vì giá trị thiếu lưu bằng 0 và sẽ bị đọc nhầm như dữ liệu thật. Tệp hỏng/thiếu cột/sai kiểu cũng báo lỗi, không im lặng.
- **Máy khách**: không cần mã mới. `ServerClient.batch` đã gửi thẳng mảng NumPy đúng kiểu mà không chép, nên `client.batch(table.column("q"))` gửi thẳng vùng mmap (có kiểm thử xác nhận dùng chung bộ nhớ).
- **Máy chủ (Rust)**: `rust/src/columns.rs` đọc/ghi cùng định dạng (CRC32, căn hàng, kiểm biên, kiểm CRC từng cột). Cách dùng: `synbit-server --table bang.sbcl --column ten_cot`. Máy chủ nhận ra tệp cột bằng chữ ký đầu tệp; kiểu cột phải khớp bảng đầu tiên của chương trình (`--column là f32, nhưng bảng của chương trình là i32`), và mọi lỗi bị chặn trước khi mở cổng. Tệp thô `.bin` vẫn chạy như cũ.
- **Hai bên Python/Rust giống nhau từng byte**: `tests/data/sample.sbcl` (36.864 byte, 6 cột, `zone_rows` = 16; gồm khúc không có dòng nào có mặt, NaN, vô cực và -0.0) do Python ghi; kiểm thử Python so từng byte với tệp này, kiểm thử Rust `reproduces_the_file_python_wrote` tự ghi lại cùng nội dung rồi đọc ngược. Đổi định dạng mà quên một bên thì một trong hai kiểm thử đỏ.

Chưa kiểm được / chưa làm: `PUT /table` của máy chủ vẫn nhận bảng thô (chưa nhận tệp cột qua mạng); máy chủ mới thử bằng backend CPU với tệp cột (đường card dùng cùng mảng từ khóa đã đọc, nhưng chưa có kiểm thử riêng); Rust chưa mở ra cho Python qua FFI (không cần cho việc trên); chưa đo tệp lạnh trên đĩa.

`Table.verify(workers=N)` kiểm CRC song song: mỗi cột chia khối 4 MiB, ghép CRC các khối bằng `crc32_combine` (định dạng tệp không đổi, kết quả bằng bản một luồng). Cột 779 MB: 773 ms (1 luồng) → 249 ms (8 luồng). Số đo và ứng dụng cho ảnh chụp SynVec/synGraph: `results/snapshot_columns.md`.

## Giới hạn và điều cần biết

- Chỉ 3 kiểu 32 bit (`i32`, `u32`, `f32`), đúng với kiểu SynBit đang chạy. Chưa có chuỗi, kiểu 64 bit, cột lồng.
- Không nén. Dữ liệu ngẫu nhiên gần như không nén được (đã đo ở `results/loop_to_matrix.md`); dữ liệu thật có thể khác.
- Windows: `os.replace` báo `PermissionError` nếu tệp đích đang mở hay đang mmap; đóng `Table` trước khi ghi đè. `Table.close()` báo `BufferError` khi còn mảng NumPy đang nhìn vào vùng mmap (giữ nguyên hành vi của mmap, không nuốt lỗi).
- Chưa có đường Arrow → card không qua tệp; `to_arrow`/`from_arrow` chỉ đổi qua lại (cần `pyarrow`, không bắt buộc).
- Đây là định dạng bảng, chưa phải định dạng trao đổi đã cố định: phiên bản chỉ được đổi qua nâng phiên bản (1 → 2 thêm min/max theo khúc; tệp phiên bản 1 vẫn đọc được).
- Việc bỏ qua khúc khi lọc trong `streaming` **chưa làm**: hiện chỉ có `chunk_bounds`; số đo nguyên mẫu ở `results/columns_cold.md` (chỉ có lợi khi dữ liệu có thứ tự, ví dụ theo thời gian).

## Cách tái hiện

```
.venv-duel\Scripts\python experiments\loop_to_matrix\column_random_access.py
.venv-duel\Scripts\python experiments\loop_to_matrix\columns_load.py
.venv\Scripts\python -m unittest tests.test_columns tests.test_streaming tests.test_server   # tests.test_columns: 14 kiểm thử, 1 bị bỏ qua nếu thiếu pyarrow
```
