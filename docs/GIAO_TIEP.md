# Giao tiếp giữa ứng dụng và SynBit: máy chủ nền, gom lô, gọi không chờ

Tình huống thường gặp: người dùng nhờ AI viết thuật toán bằng SynBit, rồi giữ
phần còn lại của hệ thống bằng Node.js, Go hoặc Python như cũ. SynBit chạy riêng
thành một **máy chủ nền** (`synbit-server`, viết bằng Rust); ứng dụng gọi nó qua
mạng nội bộ. Tài liệu này nói cách nối, cách gom lô, cách gọi không chờ, và mức
đã kiểm chứng.

Ứng dụng Go còn có thể bỏ máy chủ và gọi thẳng lõi ngay trong tiến trình, giữ
dữ liệu trên card: xem [GO.md](GO.md) (gồm cả số so sánh với máy chủ).

Trên Linux, máy chủ có sẵn trong ảnh Docker, không cần cài Rust: xem [DOCKER.md](DOCKER.md).

## Cách chạy máy chủ

```powershell
cd server
cargo build --release
synbit-server --program kernel.json --table table.bin --listen 127.0.0.1:8080
```

- `kernel.json`: chương trình đã biên dịch (xem `bench/net_bench.py`, hàm
  `write_program`). Luồng `t` đọc hàng `t` từ một hoặc nhiều mảng đầu vào, rồi
  trả một đáp án. `table.bin` là dữ liệu dùng chung, được nạp lúc khởi động.
  Có thể thay bằng một cột của tệp cột tự mô tả: `--table bang.sbcl --column ten_cot`
  (kiểu cột phải khớp bảng của chương trình; cột có dòng thiếu bị từ chối;
  xem `results/columns.md`).
- `--backend gpu|cpu`, `--device 0`; `--max-batch` (mặc định 65536) là số yêu cầu
  nhiều nhất trong một lần chạy card; `--max-wait-us` (200) là thời gian một yêu
  cầu đơn chờ bạn đồng hành khi máy chủ đang rảnh.
- Giới hạn an toàn: `--request-timeout-ms` (30000), `--max-queue` (0 = không
  giới hạn), `--max-body-bytes` (16 MiB), `--shutdown-timeout-ms` (5000).
- `--reduce reduce.json`: chia việc quét cho nhiều luồng card (xem `results/net.md`).
- `--then buoc_sau.json` (lặp được): nối nhiều chương trình ngay trên card, xem [WEB.md](WEB.md).

Xem [tài liệu API](WEB.md) để gọi thử, cấu hình số cột (`--fields`), chạy lô xen kẽ
(`--pipeline-depth`), đặt khoá truy cập và gửi hàng nhiều cột.

## Các đường gọi

| Đường | Việc |
|---|---|
| `GET /?q=<số>` | một giá trị, trả về đáp án dạng chữ, dùng cho chương trình một cột |
| `POST /batch` | gửi nhiều hàng dưới dạng JSON hoặc các số 32 bit little-endian, nhận một đáp án mỗi hàng theo đúng thứ tự |
| `GET /info` | trang tự mô tả: kiểu và tên cột, kiểu đáp án, giới hạn, phiên bản bảng và cấu hình khoá |
| `GET /healthz` (`/readyz`) | kiểm tra sẵn sàng (200 hoặc 503), kèm kiểu dữ liệu và giới hạn |
| `PUT /table` | đổi bảng khi đang chạy, cần khoá quản trị |
| `GET /stats` | bộ đếm: số lô, số yêu cầu, lô lớn nhất, lỗi, hết giờ, bị từ chối |
| `GET /metrics` | cùng số liệu theo dạng Prometheus |

Xem [bảng mã lỗi HTTP](WEB.md#gửi-yêu-cầu-post-batch) để xử lý lỗi đầu vào, khoá
sai, quá hạn và lỗi thực thi.

Tắt êm: khi nhận Ctrl-C hoặc SIGTERM, máy chủ ngừng nhận kết nối mới, trả lời nốt
các yêu cầu đang chạy (tối đa `--shutdown-timeout-ms`), rồi mới thoát.

## Gom lô: hai tầng

1. **Trong máy chủ.** Một luồng giữ card. Trong lúc card bận, yêu cầu mới tự dồn
   lại và chạy cùng một lần; lô lớn dần theo tải. Yêu cầu đơn và mảng gửi sẵn
   dùng chung một lần chạy nếu còn chỗ trong `--max-batch`. Mảng dài hơn
   `--max-batch` được cắt khúc, chạy rồi ghép lại đúng thứ tự.
2. **Trong thư viện phía ứng dụng.** Mỗi lần gọi qua mạng tốn cỡ nửa mili giây
   dù chỉ một số. `submit()` gom các giá trị mà nhiều coroutine/promise/goroutine
   gửi cùng lúc thành một `POST /batch`, rồi trả đáp án về đúng người gọi.
   Nhờ đó ứng dụng giữ cách viết "mỗi yêu cầu một lời gọi" mà vẫn được lợi từ lô.

## Dữ liệu đi thế nào với mảng lớn

Byte đến được đổi thẳng thành số 32 bit, chuyển vào vùng nhớ ghim rồi lên card;
đáp án từ card về dùng luôn làm thân trả lời. Mảng dài hơn `--max-batch` được
chia khúc mà không chép, và card nhận sẵn khúc sau trong lúc chạy khúc trước.
Thư viện Python gửi thẳng mảng NumPy của bạn nếu đã đúng kiểu (mảng liền mạch,
ví dụ `int32`); kiểu khác phải đổi nên chậm hơn một chút. Số đo trước và sau khi
bớt chép: [transport_split.md](../results/transport_split.md).

## Thư viện cho ứng dụng

Cả ba đều giữ kết nối sống (keep-alive), hiểu mã lỗi của máy chủ và nhận kiểu
dữ liệu từ `/healthz`. Các ví dụ dưới đây dùng thư viện một cột trên máy chủ
không đặt khoá. Khi cần nhiều cột hoặc cần gửi khoá, dùng HTTP theo tài liệu API
hoặc [client Node.js mẫu](../examples/web_client.mjs).

**Python** (`synbit/client.py`)

```python
from synbit.client import AsyncServerClient, ServerClient

with ServerClient("http://127.0.0.1:8080") as c:       # đồng bộ, dùng chung giữa các luồng
    answers = c.batch(values)                          # mảng NumPy vào, mảng NumPy ra

async with AsyncServerClient("http://127.0.0.1:8080") as c:   # asyncio
    answer = await c.submit(5)                         # nhiều coroutine -> một lô
    answers = await c.batch(values)
```

**Node.js / TypeScript** (`node/server_client.ts`, xuất từ `node/index.ts`)

```ts
const client = new SynbitServerClient("http://127.0.0.1:8080");
const answers = await client.batch(new Int32Array([1, 2, 3]));   // một lần gọi, trả về Int32Array
const one = await client.submit(5);                              // gom cùng lượt chạy vòng lặp sự kiện
```

**Go** (`go/`, chỉ dùng thư viện chuẩn)

```go
client, _ := synbit.New("http://127.0.0.1:8080", synbit.Options{})
defer client.Close()
answers, err := client.BatchInt32(ctx, values)
answer, err := client.SubmitInt32(ctx, 5) // nhiều goroutine -> một lô; ctx huỷ thì trả ngay
```

Ứng dụng viết bằng ngôn ngữ khác có thể gọi thẳng HTTP. Đọc `GET /info` để lấy
kiểu và thứ tự cột, rồi gửi JSON hoặc dữ liệu nhị phân qua `POST /batch`.

## Mức đã kiểm chứng

Kiểm đúng sai (đều so với NumPy): `tests/test_client.py` (12 bài: đồng bộ, không
chờ, nhiều luồng, mảng dài hơn `--max-batch`, thân quá lớn, JSON sai, kết nối bị
đóng, máy chủ bị giết giữa chừng, dùng sau khi đóng), `tests/test_server.py`,
`node/tests/test_server_client.ts` (4 bài), `go/client_test.go` (7 bài).
Chạy: `python -m unittest tests.test_client`, `node --test node/tests/test_server_client.ts`,
`cd go && go test ./...`.

Tốc độ, cùng một máy chủ trên card, bảng 1 triệu số, 200 nghìn giá trị, máy
đang bận (số này dao động mạnh, xem `results/net.md`, mục "Cách ứng dụng gọi máy
chủ"): một lời gọi GET cho mỗi giá trị chỉ được vài chục nghìn giá trị/giây;
`submit` gom lô được từ khoảng trăm nghìn (Python) đến vài trăm nghìn (Go) hoặc
gần một triệu (Node) giá trị/giây; gửi cả mảng đạt hàng triệu đến hàng chục
triệu giá trị/giây. Kết luận: **gửi mảng khi có thể; dùng `submit` khi mỗi giá trị
đến từ một yêu cầu riêng**.

## Chưa làm / giới hạn

- Đường nhanh cho ứng dụng cùng máy (vùng nhớ chung) mới ở mức đề xuất, xem
  [TU_VAN_GIAO_THUC.md](TU_VAN_GIAO_THUC.md).
- Mỗi cột đầu vào và mỗi đáp án là một số 32 bit.
- Máy chủ dùng HTTP và hỗ trợ khoá truy cập. Để mã hoá kết nối, đặt sau cổng HTTPS.
- Chưa có thư viện Java/C#/PHP; Go và Node chưa có bộ kiểm cho máy chủ bị giết
  giữa chừng như Python.
- `submit` của Python bị giới hạn bởi tốc độ asyncio (khoảng trăm nghìn lời
  gọi/giây), không phải bởi máy chủ.
- Chưa phân tải nhiều card: một máy chủ dùng một card (`--device`); muốn nhiều
  card hãy chạy nhiều máy chủ và chia ở phía ứng dụng.
- Đã thấy vài lần chạy đo bị chậm bất thường (xuống còn 1,5 đến 3 nghìn giá
  trị/giây ở chế độ GET và `submit` khi máy bận); 3 lần chạy sau đó không lặp lại.
  Chưa xác định nguyên nhân; xem `results/net.md`.
- Khi client còn đang gửi một thân yêu cầu rất lớn, máy chủ trả 413 sớm rồi đóng
  kết nối; client có thể thấy "kết nối bị ngắt" thay vì mã 413.

Xem [ghi chú cho bài báo](PAPER_NOTES.md#giao-tiếp-với-ứng-dụng-bọc-ngoài-2026-12-13) để biết cách đo và giới hạn của các kết quả trên.
