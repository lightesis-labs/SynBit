# Bộ nhận yêu cầu qua mạng: `server/` so với Node

## Cách hoạt động

`synbit-server` (Rust) nhận `GET /?q=<số>`, xếp các yêu cầu đang chờ vào một
lô, chạy kernel một lần cho cả lô trên card (mỗi luồng GPU trả lời một yêu
cầu), rồi trả từng kết quả về đúng kết nối. Bảng dữ liệu nằm sẵn trên card.
Một luồng CPU riêng giữ card: trong lúc card bận, yêu cầu mới tự dồn lại thành
lô sau.

## Cách chạy lại

```powershell
cd server
cargo +stable-x86_64-pc-windows-gnu build --release
cd ..
.venv/Scripts/python.exe -m unittest discover -s tests -p test_server.py
.venv/Scripts/python.exe bench/net_bench.py
```

Máy đo: Windows 11 (bản 26300), i5-13600K (20 luồng), RTX 4070 (driver
610.88), Node 24.12.0, rustc 1.100.1. Công cụ bắn tải (`server/src/bin/load.rs`)
chạy **cùng máy**, nên tranh CPU với máy chủ. Mỗi kết nối gửi một yêu cầu, chờ
trả lời rồi mới gửi tiếp. Mỗi số là trung vị 3 lần, mỗi lần 3 giây sau 1 giây
làm nóng. Mọi câu trả lời đều được so với NumPy. Dữ liệu sinh với seed 2024.

## Lần đo đầy đủ (máy đang bận, CPU ~52%)

Số thô: `results/net.json`. Đơn vị: nghìn lượt trả lời mỗi giây; trong ngoặc là
thời gian chờ p99 (99% yêu cầu xong trong mức này).

| Việc cho mỗi yêu cầu | Số kết nối | SynBit GPU | SynBit, CPU 1 nhân* | Node 1 tiến trình | Node 20 tiến trình |
|---|---|---|---|---|---|
| Tìm nhị phân, 1 triệu số | 64 | 63,8 (3 ms) | 80,9 (4 ms) | 9,3 (18 ms) | 25,6 (9 ms) |
| | 1024 | 51,6 (40 ms) | 60,4 (37 ms) | 9,1 (71 ms) | 77,7 (34 ms) |
| Quét 16.384 số | 64 | 20,9 (6 ms) | 0,71 (158 ms) | 6,4 (25 ms) | 23,6 (10 ms) |
| | 1024 | 56,9 (38 ms) | 0,74 (1,4 s) | 6,5 (84 ms) | 63,7 (36 ms) |
| Quét 262.144 số | 64 | 2,2 (43 ms) | không đo | 1,3 (79 ms) | 5,8 (28 ms) |
| | 1024 | **26,9 (51 ms)** | không đo | 1,3 (1,5 s) | 6,8 (2,1 s) |

\* "CPU 1 nhân" là bản thông dịch tham chiếu, dùng để kiểm tra đúng sai, không
được tối ưu tốc độ.

## Lần đo trước đó (máy vắng hơn, CPU 16–22%, chưa có việc 262.144 số)

| Việc | Số kết nối | SynBit GPU | Node 20 tiến trình |
|---|---|---|---|
| Tìm nhị phân, 1 triệu số | 1024 | 96,2 (21 ms) | 127,3 (22 ms) |
| Quét 16.384 số | 64 | 28,9 (4 ms) | 93,9 (1 ms) |
| Quét 16.384 số | 1024 | 103,9 (18 ms) | 95,1 (23 ms) |

## Đọc kết quả

- **Việc nhẹ:** card không giúp gì. Node 20 tiến trình ngang hoặc nhanh hơn.
- **Việc vừa (16 nghìn số):** ngang nhau khi có 1024 kết nối; Node tốt hơn khi
  ít kết nối.
- **Việc nặng (262 nghìn số):** với 1024 kết nối, SynBit phục vụ gấp khoảng 4
  lần Node và không bị nghẽn hàng đợi (p99 51 ms so với 2,1 giây). Với 64 kết
  nối thì ngược lại, Node gấp 2,6 lần.
- Lý do: mỗi luồng GPU tự quét cả bảng, chậm hơn một nhân CPU rất nhiều, nên
  card chỉ thắng khi có rất nhiều yêu cầu chờ cùng lúc để làm song song. Chờ
  một lô 64 yêu cầu lâu gần bằng chờ một lô hàng nghìn yêu cầu.

## Chia việc quét cho nhiều luồng card (2026-12-13)

**Nguyên nhân thua Node ở bản đầu:** mỗi yêu cầu chỉ có *một* luồng card, và
luồng đó phải quét tuần tự cả bảng. Một luồng card chậm hơn một nhân CPU nhiều
lần, và với 64 kết nối card chỉ có 64 luồng làm việc trên khoảng 70 nghìn luồng
nó có thể chạy cùng lúc.

**Cách sửa:** `--reduce reduce.json`. Kernel thứ nhất chạy `yêu cầu x parts`
luồng; luồng `t` quét một lát của bảng và ghi kết quả từng phần vào mảng nháp.
Kernel thứ hai (mỗi yêu cầu một luồng) chọn kết quả tốt nhất trong `parts` phần.
`parts = (số luồng muốn chạy cùng lúc) / (cỡ lô)`, kẹp trong [1, độ dài bảng];
số luồng muốn chạy lấy từ card (số cụm xử lý x số luồng mỗi cụm) hoặc đặt bằng
`--split-threads`. Lô càng lớn thì `parts` càng nhỏ, nên không tốn thêm khi card
đã đầy việc. Thứ tự và luật hoà (chỉ số đầu tiên ở khoảng cách nhỏ nhất) giữ
nguyên nên đáp án giống hệt bản một luồng.

Việc: quét 262.144 số tìm số gần nhất. Cùng cách đo như trên, lần đo
`results/net_split.json` (máy bận, CPU ~53%, đo sau khi sửa phép tính khoảng
cách ở mục dưới). Đơn vị: nghìn lượt/giây (p99).

| Số kết nối | SynBit, mỗi yêu cầu 1 luồng | SynBit, chia nhiều luồng | Node 20 tiến trình |
|---|---|---|---|
| 64 | 2,3 (40 ms) | **19,9 (10 ms)** | 4,3 (35 ms) |
| 1024 | 27,8 (51 ms) | **47,1 (46 ms)** | 4,6 (2,4 s) |

Lần đo trước (kernel cũ, CPU ~47%) cho bản chia 23,9 và 54,1 nghìn; chưa tách
được phần chậm đi do kernel mới hay do tải máy.

Với 64 kết nối: từ thua Node khoảng 2 lần thành nhanh hơn khoảng 4,5 lần. Với
1024 kết nối: nhanh hơn khoảng 10 lần. Giới hạn: chỉ đo việc quét
(chia đều được); việc nhẹ như tìm nhị phân vẫn do HTTP chi phối nên không đổi.
Đáp án chia phải khớp bản một luồng và NumPy (`tests/test_server.py`, gồm ngân
sách luồng lẻ 7, 50 và 100000, cả trên CPU).

## Lỗi đã sửa sau kiểm tra độc lập (2026-12-13)

- **Tìm số gần nhất sai khi hai số cách nhau hơn 2^31:** phép trừ có dấu bị
  tràn (bảng `[-2147483648, 0]`, q=2147483647 trả 0 thay vì 1). Kernel trong
  `bench/net_bench.py` giờ lấy số lớn trừ số nhỏ ở dạng không dấu; bản Node và
  đáp án NumPy tính bằng số rộng hơn. Các số ở bảng "Lần đo đầy đủ" phía trên
  đo bằng kernel cũ.
- **Tham số quá lớn:** `--max-batch`, `--split-threads` quá lớn làm bản CPU sập;
  `--device 4294967296` bị cắt thành card 0. Giờ mỗi tham số được đọc đúng kiểu
  chứa nó, ngoài phạm vi thì báo lỗi; hàng đợi không giữ chỗ trước theo
  `--max-batch`, mảng nháp chỉ lớn bằng mức thật sự cần.
- Kiểm: `tests/test_server.py` (6 bài), thêm kịch bản của phiên kiểm tra: 1800
  đáp án trên CPU và card, lỗi kernel ở mỗi tầng trả lỗi cho đúng lô và máy chủ
  chạy tiếp.

## Cách ứng dụng gọi máy chủ: GET từng số, `submit` gom lô, gửi cả mảng (2026-12-13)

Hỏi: nếu ứng dụng Python, Node hoặc Go bọc ngoài SynBit thì cách gọi nào nhanh?
Cách đo: `bench/client_bench.py` (kèm `bench/client_bench.ts` và
`go/cmd/clientbench`, chạy tự động nếu có `node`, `go`), card RTX 4070, bảng 1
triệu số, tìm nhị phân, 200.000 giá trị (riêng chế độ GET đo 20.000 giá trị vì
chậm), seed 2024, mỗi chế độ lấy trung vị 3 lần; ba lần chạy cả bộ, số dưới đây
là trung vị của ba lần. Máy khách và máy chủ cùng máy (cùng tranh CPU), máy đang
có nhiều phiên làm việc khác. Mọi đáp án được so với NumPy. Số thô: `results/client_bench.jsonl`.
Go 1.27.5 (tải từ go.dev, đối chiếu SHA-256), Node 24.12.0, Python 3.14.

Đơn vị: nghìn giá trị mỗi giây.

| Cách gọi | Python (asyncio) | Node | Go |
|---|---|---|---|
| Một GET cho mỗi giá trị, 64 kết nối | 23,6 | 27,7 | 34,8 |
| `submit` gom lô, 1024 người gọi cùng lúc | 102,7 | 774 | 73,3 (62 đến 398) |
| Gửi cả mảng, khúc 65.536 | 10.836 | 20.280 | 9.557 |
| Gửi cả mảng một lần (Python đồng bộ) | 8.555 | | |

Đọc kết quả:

- Gửi mảng nhanh hơn một GET cho mỗi giá trị khoảng 300 đến 700 lần; `submit`
  nhanh hơn khoảng 2 đến 28 lần (Go 2, Python 4, Node 28). GET từng số là cách
  đơn giản nhất mà mọi ứng dụng làm được, nên là mốc so sánh.
- `submit` của Python bị chặn bởi asyncio (mỗi coroutine tốn khoảng 10 micro giây
  riêng cho Python), không phải máy chủ; Node gom tốt nhất vì chỉ cần một lượt
  vòng lặp sự kiện. Go có khoảng dao động rất lớn giữa các lần (62 đến 398 nghìn).
- Lưu ý khi dùng `asyncio.gather` với hàng trăm nghìn coroutine cùng lúc: tổng
  thời gian tăng phi tuyến (100 nghìn: 0,8 đến 2,3 giây; 200 nghìn: 10 đến 32
  giây) vì chính Python, không phải máy chủ. Bài đo dùng 1024 người gọi cùng lúc
  như một ứng dụng thật.

Giới hạn và điều chưa rõ:

- **Chậm bất thường không giải thích được:** trong các lần chạy thử đầu (lúc máy
  bận) có chế độ rất chậm: Python GET 1,5 nghìn; Node GET 2,9 nghìn (hai lần); Go
  `submit` 1,7 và 2,7 nghìn (cả 200.000 giá trị mất 115 và 74 giây). Cùng một
  máy chủ, chạy từng ứng dụng riêng ngay sau đó thì nhanh (Go `submit` 174 đến
  413 nghìn). Không lặp lại ở 3 lần chạy cuối, trừ một lần Go `submit` còn 62 nghìn. Nghi ngờ tranh CPU hoặc card với
  các phiên khác nhưng **chưa chứng minh**; nên đo lại trên máy riêng.
- Số liệu `/stats` (`batches` 34 cho 2000 lần `submit` trong kiểm tra của Go) cho
  thấy lô có thật được gom, kể cả khi số giây dao động.
- Chỉ đo bài tìm nhị phân (việc nhẹ); việc nặng hơn làm chênh lệch giữa các cách
  gọi nhỏ đi vì thời gian tính chiếm phần lớn.

## Đo kiểu khách đến đều (2026-12-13)

Mọi bảng ở trên đo theo vòng kín, nên phần xếp hàng có thể bị che bớt. Bài đo
khách đến đều theo tốc độ cố định nằm ở `results/net_open.md` (`load --rate`). Ở
việc nặng, Node quá tải từ 5.000/s, còn SynBit giữ p50 2–3 ms tới 20.000/s.

## Giới hạn

- Số dao động mạnh theo tải của máy (cùng phép thử có lần lệch hơn 2 lần). Chỉ
  nên tin các chênh lệch lớn, như việc nặng với 1024 kết nối (mới đo trọn vẹn
  một lần).
- Ở mức trên dưới 100 nghìn lượt/giây, cả hai bên dường như bị chặn bởi phần
  HTTP và công cụ bắn tải, chưa phải bởi việc tính. Đo tách thời gian truyền và
  tính: `results/transport_split.md`.
- Mỗi kết nối xử lý lần lượt từng yêu cầu, nên lô không lớn hơn số kết nối.
- Hai lần chạy đo bị đứt vì Windows báo hết bộ đệm mạng (lỗi 10055), đều lúc
  máy đang có việc khác; một lần lúc một ứng dụng khác giữ gần 400 kết nối.
  Chưa xác định chắc nguyên nhân.
- Chỉ nhận một số 32 bit cho mỗi yêu cầu và một bảng cố định nạp lúc khởi động;
  chưa có HTTPS, đăng nhập hay đổi bảng khi đang chạy.
