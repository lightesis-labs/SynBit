# Thay vòng lặp bằng phép nhân ma trận: đo thử (2026-12-15)

**Câu hỏi:** vòng lặp mà bước sau tính từ bước trước theo quy luật đều (truy hồi tuyến tính) có đổi
được sang lũy thừa ma trận để chạy nhanh hơn mà kết quả vẫn đúng từng bit không?

**Kết luận:** được với số nguyên, khi vòng lặp dài. Không được mặc định với số thực.

## Số nguyên: Fibonacci theo modulo 2^32

| Số bước mỗi luồng | Vòng lặp (ms) | Ma trận (ms) | Ma trận nhanh hơn (lần) |
|---:|---:|---:|---:|
| 4 | 0,05–0,09 | 0,11–0,13 | không (chậm hơn) |
| 16 | 0,07–0,16 | 0,10–0,18 | không rõ |
| 64 | 0,11–0,17 | 0,09–0,11 | 1,2–1,5 |
| 256 | 0,26–0,30 | 0,07–0,13 | 2,2–3,7 |
| 1.024 | 0,86–8,96 | 0,12–0,20 | 4–76 (dao động mạnh) |
| 16.384 | 11,1–13,8 | 0,13–0,15 | 86–95 |

- Kết quả giống từng bit với bản tính tuần tự bằng NumPy: CUDA đủ 1.048.576 luồng; CPU, CUDA, Vulkan
  với 4.096 luồng đầu.
- Dưới khoảng 0,3 ms, số đo chủ yếu là phí gọi card nên tỉ lệ ở các hàng đầu chỉ để tham khảo.

## Số thực 32 bit: x = a*x + b (a = 0,999, b = 0,5)

| Số bước | Số ô lệch bit (trên 1.048.576) | Lệch tương đối lớn nhất | Ma trận nhanh hơn (lần) |
|---:|---:|---:|---:|
| 4 | 482.467 | 2,4e-07 | khoảng 1 |
| 64 | 1.040.113 | 8,5e-07 | 1,2–1,4 |
| 1.024 | 1.048.576 | 5,0e-06 | 4–6 |
| 16.384 | 1.048.576 | 3,9e-05 | 67–93 |

Đổi thứ tự tính làm tròn số khác đi. Theo quy tắc dự án, với số thực chỉ được làm thành tuỳ chọn
lúc chạy, không bật mặc định. Phần số thực chỉ đo trên CUDA.

## Cách đo và giới hạn

- Mã: `experiments/loop_to_matrix/recurrence.py`. Chạy: `.venv-duel\Scripts\python experiments\loop_to_matrix\recurrence.py`.
- RTX 4070, driver 610.88, Windows 11, Python 3.12.12, NumPy 2.5.5, hạt giống 2026. Chỉ đo kernel,
  dữ liệu sẵn trên card, trung vị 15 lần; chạy 2 lượt và ghi khoảng. Máy dùng chung (card bận tới 51%).
- Các bảng trên dùng kernel ma trận **viết tay**. Phần trình biên dịch tự đổi được đo riêng ở dưới.
- Mới thử trường hợp mọi luồng cùng số bước, ma trận 2×2. Ma trận cạnh k tốn khoảng k³ phép nhân mỗi
  bước bình phương, nên với nhiều biến trạng thái điểm hòa vốn sẽ xa hơn (chưa đo).

## Trình biên dịch tự đổi (số nguyên)

Cả trình biên dịch Python và Rust (JS/TS đi qua bản Rust) nay tự nhận ra vòng lặp loại này và sinh
ra cùng một chuỗi lệnh. Mã người dùng không phải sửa. Không đổi định dạng chương trình hay mã lệnh.

**Khi nào được đổi** (thiếu một điều thì giữ vòng lặp thường):

- kernel chỉ có đúng một vòng lặp (sau khi `for` đã đổi thành `while`);
- điều kiện dạng `i < n` (cũng `<=`, `>`, `>=`), `i` cộng hoặc trừ một số cố định mỗi bước;
- thân vòng lặp chỉ gồm phép gán số nguyên thẳng hàng: không `if`, không đọc/ghi mảng;
- giá trị mang sang bước sau chỉ kết hợp bằng cộng, trừ, nhân hoặc dịch trái với số không đổi;
  phép chia, dịch phải, phép bit chỉ được dùng trên giá trị không đổi trong vòng lặp;
- tối đa 4 giá trị mang sang bước sau.

**Lúc chạy** mới quyết định nhảy: số bước lớn hơn max(32, 16·k²) (k là số giá trị mang sang), không
vượt giới hạn vòng lặp, biến đếm không tràn. Không đạt thì chạy vòng lặp thường, lỗi báo như cũ.

**Đo** (`experiments/loop_to_matrix/auto.py`; cùng mã nguồn, bật so với tắt; kết quả bằng nhau ở mọi
hàng). Số là "nhanh hơn bao nhiêu lần", dưới 1 nghĩa là chậm hơn:

| Máy chạy | Số bước | 1 giá trị | 2 giá trị | 4 giá trị |
|---|---:|---:|---:|---:|
| CUDA, 1.048.576 luồng | 16.384 | 230 | 122 | 46 |
| CUDA | 1.025 | 13 | 5,6 | 3,8 |
| CUDA | 257 | 4,7 | 3,8 | 2,6 |
| CPU, 4.096 luồng | 16.384 | 3,9 | 1,5 | 2,7 |

- 33–65 bước: xấp xỉ ngang nhau, số đo nhiễu (CUDA 0,78–2,9 lần).
- CPU với số bước nhỏ hơn: 0,9–1,06 lần; có một số đo lẻ 0,72 (2 giá trị, 1.025 bước).
- Đo một lượt, máy dùng chung; card bận khoảng 1% khi đo CPU.

**Một cách làm đã thất bại.** Bản đầu kiểm tra từng điều kiện bằng một lệnh nhảy riêng tới cùng một
chỗ. Các lệnh nhảy khi đó không còn lồng nhau như `if`/`else`, bộ chạy CPU phải chuyển sang cách dịch
chậm: 2 và 4 giá trị chỉ còn 0,19–0,45 lần, kể cả khi không nhảy. Sửa: gộp mọi điều kiện thành một
cờ rồi nhảy một lần. Bài kiểm thử `tests/test_linear_loops.py` giữ yêu cầu này.

## Quét chuỗi dài bằng máy trạng thái (DFA), chia khúc rồi ghép (đo 15/12/2026)

Mỗi ký tự là một phép đổi trạng thái; ghép các phép đổi có tính kết hợp nên cắt chuỗi thành khúc được.
Mỗi khúc tính kết quả cho **mọi** trạng thái đầu (tốn S lần việc), rồi một luồng ghép các khúc.
Kết quả giống từng bit với vòng lặp tuần tự ở mọi hàng. Bảng chuyển ngẫu nhiên, 4 ký tự.

| Trạng thái S | Độ dài | Tuần tự 1 luồng (ms) | Khúc tốt nhất | Chia khúc + ghép (ms) | Nhanh hơn (lần) |
|---:|---:|---:|---:|---:|---:|
| 4 | 65.536 | 4,0 | 256 | 0,09 | 43 |
| 4 | 1.048.576 | 63 | 4.096 | 0,36 | 174 |
| 4 | 4.194.304 | 294 | 4.096 | 0,54 | 547 |
| 16 | 4.194.304 | 298 | 4.096 | 0,75 | 396 |

- Quá nhiều khúc (65.536) thì bước ghép tuần tự thành nút cổ chai (4,6–7,4 ms): chỉ 0,55–60 lần.
- **Giới hạn quan trọng:** đối chứng là *một luồng card* chạy tuần tự, vốn rất chậm. Chưa đo đối chứng
  công bằng trên CPU (một nhân quét tuần tự), nên con số "lần" không dùng để quảng cáo.
  Ghép khúc kiểu này cũng không phải ma trận kiểu nhân số; đây là ghép hàm, cùng nguyên lý kết hợp.
- Mã: `experiments/loop_to_matrix/dfa_scan.py`; RTX 4070, trung vị, một lượt, hạt giống 2026.
- Chưa làm tự động trong trình biên dịch; kernel viết tay bằng SynBit.

## Đưa bảng dữ liệu lên card theo từng định dạng (đo 15/12/2026)

Bảng 3 cột (i32, u32, f32), tính từ lúc mở tệp tới lúc cả ba cột nằm trên card; từng cột được so khớp
từng bit với dữ liệu gốc. Tệp đã nằm trong bộ đệm của hệ điều hành. Trung vị 5 lần, một lượt.

| Định dạng | Cỡ tệp (1.048.576 dòng) | Thời gian (ms) | So với cột thô |
|---|---:|---:|---:|
| JSON, mảng các bản ghi | 64,0 MB | 1.293 | 110 lần chậm hơn |
| JSON, theo cột | 46,1 MB | 786 | 67 lần |
| CSV | 44,0 MB | 689 | 59 lần |
| Cột thô, `numpy.fromfile` + chép | 12,6 MB | 11,7 | 1 |
| Cột thô, `FileReader` (chép cả tệp một lần) | 12,6 MB | 5,9 | 0,5 |

Với 65.536 dòng: JSON bản ghi 43 ms, JSON cột 27, CSV 25, cột thô 0,18–0,35.

- Phần chậm của JSON/CSV là **phân tích chữ ở CPU bằng Python**, không phải đường truyền. Tệp cột
  thô cũng nhỏ hơn 3,5–5 lần.
- Giới hạn: bộ phân tích là Python thuần (`json`, `numpy.loadtxt`); phần mềm C++ như simdjson hay
  Arrow CSV sẽ nhanh hơn nhiều, nên khoảng cách với bản tối ưu là nhỏ hơn con số trên. Chưa đo Arrow,
  Parquet, nén, tệp chưa nằm trong bộ đệm, chuỗi chữ hay giá trị rỗng, và chưa thử phân tích JSON
  trên card.
- Mã: `experiments/loop_to_matrix/format_load.py`; RTX 4070, Windows 11, Python 3.12.12.

### Đo thêm với Apache Arrow (pyarrow 26.0.1, cùng bảng, cùng cách đo)

| Định dạng (1.048.576 dòng) | Cỡ tệp | Thời gian (ms) |
|---|---:|---:|
| JSON bản ghi, `json` Python | 64,0 MB | 1.318 |
| JSON từng dòng, Arrow | 64,0 MB | 194 |
| CSV, `numpy.loadtxt` | 44,0 MB | 750 |
| CSV, Arrow | 44,0 MB | 85 |
| Parquet không nén, Arrow | 14,3 MB | 40 |
| Parquet nén zstd, Arrow | 13,8 MB | 33 |
| Arrow IPC (đọc ánh xạ bộ nhớ) | 12,6 MB | 27 |
| Cột thô, `numpy.fromfile` | 12,6 MB | 17 (lượt này; lượt trước 12) |
| Cột thô, `FileReader` | 12,6 MB | 6,4 |

- Arrow thu hẹp khoảng cách đúng như dự đoán: CSV 8,8 lần nhanh hơn bản Python, JSON 6,8 lần. Nhưng
  JSON/CSV qua Arrow vẫn chậm hơn cột thô 13–30 lần; Parquet và IPC chỉ chậm hơn 4–6 lần ở bước
  `to_numpy` + ép kiểu + chép lên card (chưa dùng cách chép thẳng không qua bản sao).
- Dữ liệu ngẫu nhiên nên nén hầu như không giảm cỡ tệp (13,8 so 14,3 MB); dữ liệu thật sẽ khác.
- Số đo dao động giữa các lượt (cột thô 12 và 17 ms); kết luận chỉ đúng về bậc độ lớn.
- Kết luận cho thiết kế định dạng: Arrow IPC đã gần bằng cột thô, cho kèm kiểu và tên cột, nên có
  lý do để dùng Arrow thay vì tự đặt định dạng mới; phần còn thiếu là chép thẳng các khối Arrow lên
  card không qua bản sao (chưa làm).
