# Tách thời gian truyền và thời gian tính (2026-12-13)

Câu hỏi: có cần một giao thức mới thay HTTP để gọi `synbit-server` không?

## Cách đo

```
cd server && cargo build --release
python bench/split_time_bench.py --rounds 9
```

- Một kết nối giữ mở, gửi lần lượt từng yêu cầu `POST /batch` (không xếp hàng),
  máy chủ chạy với `--max-wait-us 0 --pipeline-depth 1`. Mọi đáp án so với NumPy.
- **Tổng**: một lượt đi về, dùng máy khách viết tay trên socket (rẻ nhất có thể).
- **Tính**: thời gian trong lõi, gồm cả chép lên card, chạy và đọc về
  (`batch_ns_total` của `/stats`).
- **TCP trơn**: gửi và nhận đúng số byte đó với một tiến trình chỉ dội lại. Giao
  thức nào chạy trên socket cũng phải trả phần này.
- **Phần còn lại** = tổng − tính − TCP trơn: đọc HTTP, xếp hàng, chép bộ nhớ, đánh
  thức luồng. Đây là **trần** của phần một giao thức socket mới có thể bỏ; trong
  đó có cả những thứ giao thức nào cũng phải làm.
- **Thư viện**: cùng yêu cầu qua `synbit.client.ServerClient`.
- Hai việc: tìm nhị phân trong 1 triệu số (nhẹ) và quét 262.144 số (nặng).
  Seed 2024, RTX 4070 (driver 610.88), i5-13600K, Windows 11. Tệp chạy máy chủ
  SHA-256 `5e2f9595…`. Số thô: `results/transport_split.json`.

**Máy không vắng:** CPU bận 48–57% do việc khác suốt lúc đo, đã chờ 7 phút mà
không giảm. Vì vậy bảng dưới lấy **lượt ít bị quấy nhất** trong 9 lượt (trường
`best`); số trung vị có trong tệp thô, thường cao hơn 1,2–3 lần.

## Một yêu cầu mỗi lần (mili giây, trung bình trong lượt)

| Việc | Số hàng | Tổng | Tính | TCP trơn | Phần còn lại | Thư viện Python |
|---|---:|---:|---:|---:|---:|---:|
| Nhẹ | 1 | 0,15 | 0,08 | 0,02 | 0,04 | 0,33 |
| Nhẹ | 1.024 | 0,39 | 0,14 | 0,05 | 0,19 | 0,52 |
| Nhẹ | 16.384 | 0,62 | 0,16 | 0,10 | 0,36 | 1,56 |
| Nhẹ | 65.536 | 1,64 | 0,40 | 0,31 | 0,92 | 3,77 |
| Nhẹ | 262.144 | 11,3 | 1,73 | 3,59 | 5,97 | 27,2 |
| Nặng | 1 | 5,44 | 5,15 | 0,06 | 0,23 | 5,76 |
| Nặng | 1.024 | 1,65 | 1,14 | 0,05 | 0,46 | 1,61 |
| Nặng | 16.384 | 8,94 | 7,96 | 0,10 | 0,88 | 12,1 |

## Nhiều kết nối, mỗi yêu cầu một giá trị

| Việc | Kết nối | Nghìn yêu cầu/giây | Số hàng mỗi lô | Lõi bận |
|---|---:|---:|---:|---:|
| Nhẹ | 64 | 40,9 | 34 | 27% |
| Nhẹ | 1024 | 35,7 | 83 | 24% |
| Nặng | 64 | 21,0 | 39 | 67% |
| Nặng | 1024 | 45,5 | 134 | 60% |

## Đọc kết quả

- **Việc nặng:** thời gian tính chiếm khoảng 70–95%. Đổi giao thức gần như không
  giúp gì (lý thuyết nhiều nhất khoảng 1,1–1,4 lần).
- **Việc nhẹ:** phần còn lại chiếm khoảng 25–60% tổng. Một giao thức socket mới,
  nếu bỏ được **toàn bộ** phần đó (không thực tế), nhanh hơn nhiều nhất khoảng
  1,4 lần (1 hàng) đến 2,4 lần (16.384 hàng).
- Với mảng lớn, phần còn lại tăng theo số byte, gợi ý nó chủ yếu là **chép dữ
  liệu** (thân yêu cầu → mảng số → từng khúc → lô → thân trả lời, xem
  `server/src/main.rs` và `server/src/batcher.rs`). Đây là suy luận từ mã, chưa đo
  từng bước. Nếu đúng thì bớt chép ngay trên HTTP được, không cần giao thức mới.
- **Thư viện Python** ở việc nhẹ chậm hơn máy khách viết tay khoảng 1,3–2,5 lần
  (chưa kể dòng 262.144); ở việc nặng gần bằng, tới 1,35 lần. Phần này nằm ở phía
  ứng dụng, giao thức mới không tự chữa.
- **Nhiều yêu cầu nhỏ:** lõi rảnh phần lớn thời gian ở việc nhẹ. Chưa tách được
  bao nhiêu là do HTTP, bao nhiêu do công cụ bắn tải tranh CPU cùng máy.
- **Bộ nhớ chung** (cùng máy, bỏ cả socket) có trần là tổng chia tính, tới vài
  lần cho mảng lớn việc nhẹ.

**Kết luận:** chưa làm giao thức mới. Việc nên làm trước: bớt chép trong máy chủ
và xem lại đường gửi mảng của thư viện Python, rồi đo lại.

## Giới hạn

- Số của mảng 262.144 hàng **không ổn định**: các lần chạy xen kẽ ngắn cho máy
  khách viết tay 4,1 và 5,4 ms, thư viện 13,4 và 7,7 ms, khác xa bảng trên. Đừng
  dùng dòng này để so tỉ lệ cho đến khi đo trên máy vắng.
- "Tổng" gồm cả việc máy khách đo so đáp án theo byte (khoảng 1 MB ở mảng lớn
  nhất), nên "phần còn lại" hơi cao hơn thật.
- Máy khách, máy chủ và tiến trình dội lại cùng máy; chưa đo qua mạng thật.
