# Tệp cột đọc lên card khi không qua bộ đệm hệ điều hành

Ngày đo: 15/12/2026. Máy: Windows 11, RTX 4070, đĩa H: là NVMe WD Blue SN570 1TB, RAM 48 GB. Bảng 3 cột (i32, u32, f32), hạt giống 2026. Mỗi số là trung vị của 5 lần sau 1 lần khởi động. Chạy: `PYTHONIOENCODING=utf-8 .venv-duel\Scripts\python bench\columns_cold.py <thư mục>`.

## Cách đo và giới hạn

- Không có quyền quản trị nên **không xả được bộ đệm của hệ điều hành**. Thay vào đó dùng `FileReader(direct=True)` (cờ NO_BUFFERING): mỗi lần đọc đi thẳng xuống đĩa, tương đương tệp "lạnh" ở phía hệ điều hành.
- Bộ nhớ đệm bên trong chính ổ SSD vẫn có thể giúp; số này có thể hơi đẹp hơn tệp lạnh thật. **Chưa đo ổ HDD** (có ST2000DM008 trên máy).

## Kết quả (mở + đưa 3 cột lên card)

| dòng | tệp | qua bộ đệm (nóng) | thẳng xuống đĩa | lần đầu | tốc độ đĩa |
|---|---|---|---|---|---|
| 1.048.576 | 13 MB | 4,5 ms | 5,8 ms | 11,2 ms | 2.156 MB/s |
| 16.777.216 | 201 MB | 36,0 ms | 65,4 ms | 90,3 ms | 3.079 MB/s |
| 67.108.864 | 805 MB | 192,7 ms | 270,0 ms | 288,7 ms | 2.982 MB/s |

## Kết luận

- Tệp lạnh trên NVMe chỉ chậm hơn tệp nóng 1,3–1,8 lần, và đạt ~3 GB/s, gần mức tối đa của ổ này. Phần lớn lợi thế của định dạng cột (không phải đọc chữ, không sao chép lại) vẫn giữ khi tệp chưa nằm trong bộ đệm.
- Với tệp lớn, cổ chai là tốc độ đĩa, nên "vừa đọc vừa tính" (gối đầu) có chỗ để lợi; với tệp nhỏ thì phí cố định (mở, tiêu đề) chiếm phần lớn.
- Chưa biết: HDD, ổ nhiều tiến trình tranh nhau, truy cập ngẫu nhiên khi lạnh.

## Vừa đọc vừa tính (gối đầu) trên một cột

Đo `bench/columns_overlap.py` (`streaming.reduce` qua `ColumnRef`; trung vị 11 lần sau 1 lần khởi động; kết quả mọi cách bằng kết quả chuẩn tính khi dữ liệu nằm sẵn trên card). Hai bài: **nhẹ** = lọc x>0 + bình phương; **nặng** = lọc x>0 + 24 phép map nối tiếp. Thẳng đĩa bắt buộc gối đầu nên không có số "tuần tự". Hạt giống 2026; đĩa NVMe như trên; một lần chạy.

| dòng | bài | khúc | tuần tự (qua đệm) | gối đầu (qua đệm) | gối đầu (thẳng đĩa) |
|---|---|---|---|---|---|
| 16,8 triệu (67 MB) | nhẹ | 1 triệu | 35,4 | 28,0 | 36,5 |
| | nhẹ | 4 triệu | 31,2 | 19,8 | 29,4 |
| | nặng | 1 triệu | 71,2 | 68,9 | 71,4 |
| | nặng | 4 triệu | 60,7 | 35,4 | 39,5 |
| 67 triệu (268 MB) | nhẹ | 1 triệu | 249,9 | 183,4 | 152,3 |
| | nhẹ | 4 triệu | 198,9 | 102,1 | 121,9 |
| | nặng | 1 triệu | 363,2 | 354,6 | 347,7 |
| | nặng | 4 triệu | 239,1 | 189,1 | 160,1 |

(đơn vị ms)

- **Khúc 4 triệu dòng: gối đầu nhanh hơn tuần tự 1,26–1,95 lần** ở cả bốn ô, kể cả bài nặng. Khúc 1 triệu: lợi 1,3–1,4 lần ở bài nhẹ nhưng gần như không lợi (1,02–1,03 lần) ở bài nặng.
- Bài "nặng" **không nặng về phần tính trên card**: dữ liệu nằm sẵn thì chỉ 1,3 ms (16,8 triệu dòng) và 2,7 ms (67 triệu dòng). Phần chậm thêm là phí cố định cho mỗi khúc (24 phép map nối tiếp), nên khúc nhỏ ⇒ nhiều khúc ⇒ mất hết lợi gối đầu. Chưa có bài tính nặng thật trên card để thử trần lợi.
- Thẳng đĩa không chậm hơn đáng kể qua đệm (xấp xỉ, đôi chỗ nhanh hơn): đọc đĩa không phải cổ chai chính ở cỡ tệp này.
- Còn dao động giữa các lần chạy (so với lần đo 5 lần trước: tuần tự 67 triệu/1 triệu từ 134 lên 250 ms); coi mỗi ô là ±30%. Gợi ý thực dụng: dùng khúc lớn (≥ 4 triệu dòng).
- Lỗi "tệp đang được dùng" khi xoá thư mục tạm cuối bài đo **không phải lỗi của `ColumnRef.open`**: phiên giữ mã cột không tái hiện được (cpu, gpu, direct đều xoá được; `np.memmap` tự nhả khi mảng bị giải phóng). Nhiều khả năng do chính bài đo còn giữ tham chiếu khi dọn thư mục, nên bài đo dùng `ignore_cleanup_errors=True`.

## Nguyên mẫu: min/max theo khúc để bỏ qua khúc khi lọc

Đo `bench/columns_zonemap.py` (chưa đổi định dạng tệp). Cột 67 triệu dòng đã sắp xếp theo thời gian (tăng dần có nhiễu), khúc 4 triệu dòng (16 khúc), lọc `x > ngưỡng` rồi `x % 7`, cộng; trung vị 7 lần, một lần chạy; kết quả bằng đọc cả cột (đã `assert`).

| dòng được chọn | khúc phải đọc | đọc cả cột | bỏ khúc | nhanh hơn |
|---|---|---|---|---|
| 0,1% | 1/16 | 83,5 ms | 4,2 ms | 19,6 lần |
| 1% | 1/16 | 111,9 ms | 8,3 ms | 13,5 lần |
| 10% | 2/16 | 139,1 ms | 17,2 ms | 8,1 lần |
| 50% | 9/16 | 150,7 ms | 98,9 ms | 1,5 lần |

- Tính min/max cho 16 khúc một lần: 140,6 ms (bằng ~1 lần đọc cả cột), nên đáng khi cột được lọc từ 2 lần trở lên; khi ghi tệp có thể tính sẵn và lưu trong tiêu đề.
- **Chỉ lợi khi dữ liệu có thứ tự** (theo thời gian, theo khoá). Với cột xáo trộn, mọi khúc đều có max lớn nên không bỏ được khúc nào; chưa đo ca này.
- Hạn chế: đường "bỏ khúc" đọc qua `np.memmap` (bộ đệm hệ điều hành), đường "cả cột" đọc qua `ColumnRef` (cùng bộ đệm, nhưng khác đường chép); chênh lệch tuyệt đối có thể lệch vài chục phần trăm, thứ tự độ lớn thì không.

### Đo lại bằng bản thật (SBCL v2, `Table.chunk_bounds`)

Cùng `bench/columns_zonemap.py`, nay min/max đọc từ tệp (không tính lại): **0,33 ms cho 16 khúc** (thay vì 140,6 ms của nguyên mẫu). Kết quả vẫn bằng đọc cả cột (`assert`).

| dòng được chọn | khúc phải đọc | đọc cả cột | bỏ khúc | nhanh hơn |
|---|---|---|---|---|
| 0,1% | 1/16 | 221,0 ms | 17,6 ms | 12,5 lần |
| 1% | 1/16 | 308,2 ms | 24,9 ms | 12,4 lần |
| 10% | 2/16 | 352,7 ms | 22,3 ms | 15,8 lần |
| 50% | 9/16 | 190,7 ms | 126,9 ms | 1,5 lần |

- Số tuyệt đối của "đọc cả cột" cao hơn lần đo nguyên mẫu 1,4–2,5 lần (221 so với 83 ms ở 0,1%) và không đều giữa các ô: máy đang bận (nhiều phiên cùng chạy), chưa kiểm tải trước khi đo. Chỉ tin thứ tự độ lớn: 12–16 lần khi chọn ≤10%, 1,5 lần khi chọn 50%.
- Cột xáo trộn (không có thứ tự) vẫn chưa đo.
