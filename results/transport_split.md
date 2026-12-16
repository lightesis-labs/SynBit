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

## Bớt chép dữ liệu (2026-12-15)

Đã làm đúng kết luận ở trên: bớt chép ngay trên HTTP, không đổi giao thức, đáp án
không đổi.

**Trước khi sửa**, thời gian từng bước trong máy chủ (gắn đo tạm, đã gỡ),
`--pipeline-depth 1`, trung vị, mili giây:

| Số hàng | Nhận thân | Đổi byte thành số | Xếp lô + tính | Đóng gói trả lời |
|---:|---:|---:|---:|---:|
| 65.536 | 0,09 | 0,01 | 0,60 | 0,06 |
| 262.144 | 0,79 | 0,30 | 1,55 | 0,40 |
| 1.048.576 | 3,73 | 0,98 | 4,45 | 1,49 |

TCP trơn (chỉ dội byte) cho cùng cỡ: 0,12 / 0,92 / 4,43 ms.

**Đã sửa**
- Máy chủ đổi byte thành số ngay khi nhận (không còn mảng byte trung gian), dành
  chỗ trước nhưng không quá 8 lần số byte đã thật sự tới.
- Mảng dài hơn `--max-batch` được chia khúc trên cùng một vùng nhớ.
- Lô chỉ có một yêu cầu mảng thì đưa thẳng vào lõi và trả thẳng đáp án.
- Thân trả lời dùng luôn vùng nhớ đáp án.
- `ServerClient` gửi thẳng mảng của người gọi (không `tobytes`); đáp án từ 64 KiB
  trở lên đọc thẳng vào mảng NumPy.

**Cả hai đầu cũ so với cả hai đầu mới** (thư viện Python, mili giây, hai lượt đo
xen kẽ cùng ngày; lượt 1 giả lập thư viện cũ bằng đúng các phép chép của nó, lượt
2 chạy đúng tệp thư viện cũ):

| Số hàng | Lượt 1: trước → sau | Lượt 2: trước → sau |
|---:|---|---|
| 65.536 | 0,93 → 0,71 | 1,40 → 0,84 |
| 262.144 | 5,47 → 4,43 | 7,63 → 5,07 |
| 1.048.576 | 23,3 → 15,8 | 29,0 → 17,9 |

- Mảng lớn nhanh hơn khoảng 20–40%.
- Lượt 3 (sau khi người kiểm độc lập tìm ra thư viện vẫn chép mảng đúng kiểu một
  lần rồi mới sửa, kiểm bằng `np.shares_memory`; trước sửa cấp 15,3 MiB cho mảng
  15,3 MiB, sau sửa gần 0), thư viện, mili giây trung bình: 65.536 hàng 0,84 → 0,67;
  262.144 hàng 4,43 → 3,39; 1.048.576 hàng 17,1 → 14,4. Cùng chiều với hai lượt trên.
- 1 đến 16.384 hàng: không đổi trong sai số (chênh dưới 0,02 ms).
- Đã thử và bỏ: đọc thẳng vào mảng cho cả đáp án nhỏ (không lợi gì).
- Đã thử, chưa đổi mặc định: `--max-batch 1048576` làm thời gian trong lõi của
  mảng 1 triệu hàng giảm từ khoảng 12 xuống 8 ms, nhưng cả lượt đi về chỉ lợi
  khoảng 7–10%. Giữ 65.536: việc nặng mà chạy một lần quá lớn sẽ chiếm card lâu,
  yêu cầu khác phải chờ (suy luận, chưa đo). Ai chỉ làm việc nhẹ với mảng lớn có
  thể tự tăng.

Cách đo lại: `python bench/transport_ab.py before=<exe cũ> after=<exe mới>
--old-client <client.py cũ>` (tìm nhị phân 1 triệu số, seed 2024, `--backend gpu
--pipeline-depth 2 --max-wait-us 0`, 8 lượt, mỗi lượt 0,25 giây mỗi cỡ, đã tắt
chế độ tiết kiệm điện của Windows cho các tiến trình). RTX 4070 driver 610.88,
i5-13600K, Windows 11, Python 3.14.5, NumPy 2.5.4, rustc 1.100.1 (gnu). CPU bận
khoảng 33% do việc khác; số ở mảng lớn dao động tới 1,5 lần giữa các lượt.

Chưa đo: mạng thật, Linux, đường CPU và Vulkan (đúng sai thì có kiểm), việc nặng.
Thư viện Go và Node không đổi.
