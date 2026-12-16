# Nạp ảnh chụp của SynVec và synGraph: cách hiện tại so với tệp cột (SBCL)

Câu hỏi: nếu ảnh chụp của SynVec / synGraph được lưu bằng tệp cột (`results/columns.md`), việc nạp lại sau khi khởi động nhanh hơn bao nhiêu? Đây là **đo thử**, chưa sửa gì trong SynVec hay synGraph (hai dự án này do phiên khác giữ); mã đo ở `experiments/snapshot_columns/snapshot_vs_columns.py`.

## Cách đo

- Máy: RTX 4070, Windows 11, 20 luồng CPU, Python 3.12 (`.venv-duel`). Card và CPU dùng chung với các phiên khác (card bận 4–23% lúc đo), nên số dao động khoảng ±20% giữa các lần chạy; ghi ở dưới là lần chạy cuối (`build/snapshot_run3.txt`, cùng kết luận ở hai lần trước).
- Tệp nằm sẵn trong bộ đệm hệ điều hành (**chưa đo tệp lạnh** cho cách hiện tại). Trung vị 5 lần (3 lần với phép nặng), trừ bảng "từng bước" là một lần chạy.
- **SynVec: ảnh chụp thật** `SynVec-bench-io/bench/io1000000/snapshot.bin`: 1.013.692 vector, 768 chiều, 795 MB, gần như toàn bộ là mã 8 bit (192 từ 32 bit mỗi dòng). Các bước của cách hiện tại mô phỏng đúng `Collection._load_snapshot`.
- **synGraph: dữ liệu tổng hợp**, vì trên máy không có kho synGraph thật nào đủ lớn: 1 triệu bản ghi, 2 quan hệ, K=16 (ids int32 + sims float32 = 256 MB), khoá JSON. Số này chỉ cho thấy cỡ lợi, không phải kho thật.

## SynVec (ảnh chụp thật)

Cách hiện tại, từng bước (một lần chạy): đọc cả tệp 283 ms, CRC32 360 ms (còn chép thêm cả tệp vì cắt `data[:-4]`), chép vào mảng của đoạn 121 ms, dựng từ điển id → vị trí 162 ms. **Tổng 1.406 ms**, rồi chép mã từ RAM lên card thêm **142 ms**. Đỉnh bộ nhớ tạm ~2,4 GB (dữ liệu + bản cắt + mảng).

Với tệp cột (mã là một cột 779 MB đúng bố cục mảng của đoạn; id và cột lọc ở tệp cột nhỏ riêng 16 MB):

| Bước | Thời gian |
|---|---|
| Mở tệp (chỉ đọc tiêu đề) | 0,27 ms |
| Mã lên thẳng card, đọc thường | 185 ms |
| Mã lên thẳng card, đọc không qua bộ đệm (gần với tệp lạnh) | 165 ms (~4,7 GB/s, tốc độ ổ) |
| Id + cột lọc → CPU + dựng từ điển | 322 ms |
| Kiểm tra tổng kiểm 779 MB, 1 luồng | 773 ms |
| Kiểm tra tổng kiểm, 8 luồng (mới) | 249 ms |

- Không kiểm tổng kiểm: ~0,5 s so với ~1,55 s hiện tại (**~3 lần**), không cần bản sao nào của mã trong RAM. Có kiểm tổng kiểm 8 luồng: ~0,75 s (**~2 lần**). SynVec dùng CRC để biết ảnh chụp hỏng mà dựng lại từ SQLite, nên số công bằng là số **có kiểm**. Hai bước (mã lên card, dựng từ điển) độc lập nhau nên có thể chạy gối nhau; chưa thử.
- Mã trên card khớp từng bit với ảnh chụp (kiểm bằng `assert`).
- Ghi tệp cột 779 MB mất ~1,3–1,6 s (chưa tối ưu; ảnh chụp hiện tại cũng ghi cùng cỡ cộng `fsync`).
- Chia mã thành 192 cột (mỗi từ một cột) cho kiểm tổng kiểm song song 4 luồng 94 ms, 8 luồng 59 ms nhưng đưa lên card mất 522 ms thay vì 185 ms, vì mỗi cột tốn một lần cấp vùng + chờ card. Một cột lớn + kiểm song song theo khối là cách tốt hơn.
- **Chưa biết** phần nạp ảnh chụp chiếm bao nhiêu trong cả quá trình mở kho (còn phát lại SQLite từ seq của ảnh chụp, dựng chỉ mục lại); đo cả quá trình cần chạy SynVec thật.

## synGraph (tổng hợp, 1 triệu bản ghi)

| Bước | Thời gian |
|---|---|
| `np.load` + lấy hết + chép vào bảng cạnh (npz 282 MB) | 447 ms |
| Mở tệp cột + chép vào bảng cạnh (cùng việc) | 211 ms |
| Mở rồi dùng thẳng vùng ánh xạ, không chép | 0,42 ms |
| ids + sims lên thẳng card | 74 ms |
| (không đổi) đọc JSON 1 triệu khoá | 88 ms |

Lợi cỡ **~0,2 s** mỗi lần nạp 1 triệu bản ghi; nhỏ hơn nhiều so với SynVec vì dữ liệu số chỉ 256 MB và phần JSON (khoá, thuộc tính, liên kết) không đổi. Chỉ đáng kể nếu bảng cạnh được dùng thẳng từ vùng ánh xạ (không chép) hay đưa thẳng lên card. Hạn chế khi áp dụng: tệp cột chỉ có `i32/u32/f32`, nên `alive` và `cut` (bool) phải đóng gói bit, `ids/sims` ba chiều phải trải phẳng, và mỗi mảng khác độ dài là một tệp riêng.

## Kết quả phụ: kiểm tổng kiểm song song (`Table.verify(workers=N)`)

Kiểm tổng kiểm là phần chậm nhất của đường nạp (~1 GB/s một luồng). Đã thêm `verify(workers=N)`: chia mỗi cột thành khối 4 MiB, tính CRC từng khối trên N luồng rồi ghép bằng `crc32_combine` (cài lại thuật toán của zlib; module `zlib` của Python không có hàm này). **Định dạng tệp không đổi**; kết quả luôn bằng bản một luồng và báo cột hỏng đầu tiên theo thứ tự tệp. Có kiểm thử cho: ghép đúng với `zlib.crc32`, nhiều cỡ khối, phát hiện hỏng.

**Lần đầu không nhanh hơn** (8 luồng 633 ms so với 774 ms một luồng). Nguyên nhân (suy ra, chưa đo riêng): mỗi lần ghép khối dựng lại ma trận 32×32 bằng Python thuần nên tốn cỡ mili-giây. Sau khi nhớ ma trận theo độ dài khối (mỗi lần ghép còn ~6 µs) thì 8 luồng còn 249 ms (3 lần). Chưa đạt 8 lần vì còn lỗi trang khi ánh xạ lần đầu (chưa kiểm chứng).

## Bảng id → vị trí (bước dựng từ điển, ~0,2–0,3 s, không phụ thuộc định dạng tệp)

Đo riêng 1.013.692 id, trung vị 5 lần (`experiments/snapshot_columns/id_map.py`; kết quả của cách 1 và 2 được kiểm bằng `assert` là hai từ điển bằng nhau):

| Cách | Thời gian |
|---|---|
| Hiện tại: giá trị là `(đoạn, int(vị trí))` | 228 ms |
| Bỏ `int()` trên từng dòng, giá trị y hệt | 185 ms (−19%) |
| Giá trị là một số nguyên (vị trí trong đoạn) | 94 ms (2,4 lần) |
| Mảng id sắp xếp + `searchsorted` (không dùng từ điển) | 85 ms |

Tra 100.000 id: `searchsorted` 6,7 ms, từ điển 39 ms. Nhưng mảng sắp xếp bất biến, còn SynVec thêm/xoá id liên tục (`where.pop`, `where.update`), nên chỉ hợp cho phần đã nằm trong ảnh chụp, cộng thêm một từ điển nhỏ cho phần mới: đổi thiết kế, không phải sửa nhỏ. Cách "bỏ `int()`" không đổi hành vi nào (giá trị vẫn là cặp, vị trí là số nguyên Python); cách "một số nguyên" đòi sửa mọi chỗ đọc `where`. Chưa áp vào SynVec.

## Giới hạn

- SynVec/synGraph chưa được sửa để dùng tệp cột; đây là số đo, chưa phải tích hợp.
- Chưa đo tệp lạnh cho cách hiện tại (cách đo không qua bộ đệm chỉ có cho đường tệp cột), chưa đo cả quá trình mở kho.
- synGraph là dữ liệu tổng hợp.
- Một máy, một card, tải nền của phiên khác.

## Tái hiện

```
.venv-duel\Scripts\python experiments\snapshot_columns\snapshot_vs_columns.py [đường_dẫn_snapshot.bin]
.venv-duel\Scripts\python -m unittest tests.test_columns
```
