# Máy chủ web SynBit: mảng, nhiều tham số, đổi bảng, khoá truy cập

Ứng dụng Node.js, Python, Go hoặc ngôn ngữ khác có thể gọi một chương trình SynBit qua HTTP. Máy chủ chạy chương trình trên CPU hoặc card đồ hoạ. Xem [hướng dẫn gom lô và thư viện phía ứng dụng](GIAO_TIEP.md).

## Chạy

```
synbit-server --program program.json --table table.bin
    [--listen 127.0.0.1:8080] [--backend gpu|vulkan|cpu] [--device 0]
    [--max-batch 65536] [--max-wait-us 200]
    [--fields N] [--pipeline-depth 1|2]
    [--reduce reduce.json] [--split-threads 0]
```

- `--backend`: `gpu` là card NVIDIA (CUDA); `vulkan` là mọi card có trình điều khiển Vulkan (AMD, Intel, tích hợp, NVIDIA); `cpu` chạy bằng bộ thông dịch trên chip thường. `vulkan` chạy lần lượt (bỏ qua `--pipeline-depth`); có `--reduce` mà `--split-threads 0` thì lấy bằng `--max-batch`. Đường này mới được kiểm thử để đúng kết quả, chưa đo tốc độ.
- `--fields N`: số cột đầu vào của mỗi hàng. Không đặt thì lấy theo chương trình: mọi mảng sau mảng bảng là cột đầu vào (có `--reduce` thì mặc định 1 cột, phần còn lại là vùng nháp).
- `--pipeline-depth 2` (mặc định): chuẩn bị lô sau trong lúc card còn chạy lô trước. `1` chạy lần lượt.
- Dựng máy chủ trên Windows không có Visual Studio: dùng bộ biên dịch GNU như `python -m synbit.rust_core build`, rồi `cargo +stable-x86_64-pc-windows-gnu build --release` trong `server/`.

## Gọi thử

Ví dụ này dùng chương trình `score` trong `bench/web_batch.py`. Chạy từ thư mục gốc sau khi dựng máy chủ. Hàm `inputs` tạo chương trình và bảng mẫu trong một thư mục tạm riêng.

```powershell
$demo = python -c "import sys,tempfile; sys.path.insert(0,'bench'); import web_batch; d=tempfile.mkdtemp(prefix='synbit-api-'); web_batch.inputs(d); print(d)"
.\server\target\release\synbit-server.exe --backend cpu --program "$demo/program.json" --table "$demo/table.bin"
```

Mở cửa sổ PowerShell thứ hai. Nếu máy chủ có khoá thường, đặt cùng giá trị `SYNBIT_TOKEN` trong cửa sổ này.

```powershell
$url = 'http://127.0.0.1:8080'
$headers = @{}
if ($env:SYNBIT_TOKEN) { $headers.Authorization = "Bearer $env:SYNBIT_TOKEN" }
Invoke-RestMethod "$url/info" -Headers $headers
Invoke-RestMethod "$url/batch" -Method Post -Headers $headers -ContentType 'application/json' -Body '[[0,-1,0.5],[1,3,1.5]]'
```

Hai hàng trả về lần lượt `1.5` và `16.5`.

## Nối nhiều chương trình trên card (`--then`)

Thêm `--then buoc2.json` (lặp lại được, chạy theo thứ tự viết) để đáp án của
bước trước thành đầu vào của bước sau mà không chép về máy hay qua mạng:

```powershell
synbit-server --program tra_cuu.json --table bang.bin --then nhay.json --then cham_diem.json
```

- Mỗi bước sau chạy một luồng cho mỗi hàng, nhận `(đáp_án_trước)` hoặc
  `(bảng, đáp_án_trước)`, không có tham số đơn, và phải trả một giá trị. Kiểu
  mảng đáp án phải trùng kiểu trả về của bước trước; bảng là bảng chung, chỉ đọc.
- Dùng được cùng `--reduce` (bước nối nhận đáp án của lượt gộp) trên `gpu`,
  `vulkan`, `cpu`. Sai hình dạng thì máy chủ không khởi động.
- Lỗi ở bất kỳ bước nào (chỉ số ngoài mảng, hết lượt lặp) làm cả lô trả 500;
  lô sau vẫn chạy bình thường.
- `/info` và `/healthz` báo kiểu `returns` của bước cuối; `/info` có thêm
  `stages` là số bước nối.
- Chưa có: bảng riêng cho từng bước, bước nhận nhiều đáp án, nhiều chương trình
  độc lập theo đường dẫn riêng (vẫn chạy mỗi chương trình một máy chủ).
- Kiểm thử: `tests/test_server_chain.py`. Số đo: `docs/PAPER_NOTES.md`.

## Trang tự mô tả `GET /info`

Gọi khi ứng dụng kết nối để biết cách gửi dữ liệu. Ứng dụng có thể bỏ qua các trường chưa dùng. Với chương trình mẫu và cấu hình mặc định, phản hồi HTTP 200 là JSON như sau.

```json
{
  "arguments": ["u32", "i32", "f32"],
  "argument_names": ["key", "delta", "weight"],
  "returns": "f32",
  "table_type": "f32",
  "generation": 0,
  "max_batch": 65536,
  "max_body_bytes": 16777216,
  "pipeline_depth": 2,
  "stages": 0,
  "auth": false,
  "table_replace": false
}
```

| Trường | Ý nghĩa |
|---|---|
| `arguments` | Kiểu theo thứ tự cột. Độ dài là số cột mỗi hàng. |
| `argument_names` | Tên cột theo cùng thứ tự, nếu chương trình lưu tên. Dùng vị trí cột khi thiếu tên. |
| `returns`, `table_type` | Kiểu của một đáp án và kiểu của một phần tử bảng. |
| `generation` | Phiên bản bảng của tiến trình hiện tại, từ 0 khi khởi động và tăng sau mỗi lần đổi bảng thành công. |
| `max_batch` | Số hàng tối đa mỗi lượt thực thi. Máy chủ tự chia yêu cầu lớn hơn. |
| `max_body_bytes` | Giới hạn số byte của toàn bộ thân yêu cầu. Giá trị 0 bỏ giới hạn này. |
| `pipeline_depth` | Số lô mà đường chạy có thể chuẩn bị hoặc xử lý xen kẽ theo cấu hình. |
| `auth`, `table_replace` | Máy chủ có bật khoá thường và có cho phép đổi bảng hay không. |

Dùng `GET /healthz` hoặc `GET /readyz` để kiểm tra máy chủ sẵn sàng. Hai đường này trả 200 khi sẵn sàng, 503 khi không sẵn sàng và có trường `ready`. Trường `argument` ở đây chứa kiểu cột đầu tiên để các thư viện một cột tiếp tục hoạt động.

## Gửi yêu cầu `POST /batch`

Mỗi hàng là một yêu cầu. Dùng `arguments` để lấy số cột và kiểu từng cột. Kiểu
`u32` nhận số nguyên từ 0 đến 4.294.967.295, `i32` từ −2.147.483.648 đến
2.147.483.647, còn `f32` là số thực 32 bit.

- **Nhị phân** (`application/octet-stream`, mặc định khi thiếu `Content-Type`). Ghi từng giá trị bằng 4 byte little-endian, hàng nối hàng, các cột theo thứ tự `arguments`. Với ba cột thì mỗi hàng chiếm 12 byte. Phản hồi 200 có cùng kiểu nội dung và một giá trị 4 byte theo `returns` cho mỗi hàng.
- **JSON** (`application/json`). Gửi mảng hàng như `[[0,-1,0.5],[1,3,1.5]]`. Với một cột, gửi mảng phẳng như `[1,2,3]`. Phản hồi 200 là mảng phẳng theo thứ tự hàng. Giá trị đầu vào phải đúng kiểu và trong phạm vi. Kết quả `f32` NaN hoặc vô cực hiện thành `null` trong JSON. Dùng nhị phân để giữ nguyên bit.
- Lô lớn hơn `--max-batch` được tách thành nhiều phần nhỏ, mỗi phần xếp hàng liên tiếp, kết quả ghép lại đúng thứ tự.
- `GET /?q=<giá trị>` dùng khi chương trình có đúng một cột và trả một đáp án dạng chữ.

Kiểm tra mã HTTP trước khi đọc kết quả. Các phản hồi lỗi có thân dạng chữ.

| Mã | Khi gặp |
|---|---|
| 400 | Thân rỗng, sai kiểu, sai số cột, thiếu byte hoặc tham số `q` sai. |
| 401, 403 | Thiếu hoặc sai khoá (401). Máy chủ chưa bật đổi bảng (403). |
| 404, 405 | Sai đường dẫn hoặc phương thức HTTP. |
| 408, 504 | Hết thời gian đọc thân (408) hoặc chờ kết quả (504). |
| 413, 415 | Thân quá giới hạn hoặc kiểu nội dung chưa được hỗ trợ. |
| 500 | Chương trình chạy lỗi hoặc đổi bảng thất bại. |
| 503 | Hàng đợi đầy, máy chủ đang tắt hoặc bộ xử lý đã dừng. |

## Đổi bảng nóng

`PUT /table` với thân là bảng mới (nhị phân hoặc JSON cùng kiểu với bảng). Trả `{"generation": n}`.

- Mỗi yêu cầu chỉ thấy **một** phiên bản bảng, kể cả yêu cầu dài đã tách nhiều phần: lệnh đổi bảng chờ các yêu cầu đang tách xếp xong rồi mới vào hàng.
- Bảng mới nạp thất bại thì bảng cũ vẫn dùng, trả lỗi 500.
- Đổi bảng cần khoá quản trị riêng, xem dưới.
- Kích thước bảng bị chặn bởi `--max-body-bytes` (mặc định 16 MiB); bảng lớn hơn thì tăng giá trị này.

## Khoá truy cập

Khoá lấy từ biến môi trường, không đưa vào dòng lệnh:

| Biến | Tác dụng |
|---|---|
| `SYNBIT_TOKEN` | Có đặt thì mọi đường (kể cả `/healthz`, `/metrics`) phải kèm `Authorization: Bearer <khoá>`, sai thì 401. |
| `SYNBIT_ADMIN_TOKEN` | Chỉ dùng cho `PUT /table`. Khoá thường không đổi được bảng; khoá quản trị không đọc được dữ liệu. Không đặt thì đổi bảng bị tắt (403). |

Nghe ngoài máy này (`--listen 0.0.0.0:...`) mà không có `SYNBIT_TOKEN` thì máy chủ từ chối khởi động. Khoá được so sánh không dừng sớm. Chạy sau HTTPS/mạng nội bộ vì giao thức không mã hoá.

## Client Node.js

`examples/web_client.mjs`: `const batch = await connect(url, {codes})`; `await batch([[...], {ten: v}])`. Tự đọc kiểu cột từ `/healthz`, kiểm tra số hợp lệ trước khi gửi, cho đổi chữ thành số bằng bảng `codes` do ứng dụng cấp (không đoán nghĩa của chữ).

## Kiểm tra và cách tái hiện

- `python -m unittest tests.test_web_batch tests.test_server tests.test_client -v`: 22 bài đạt. Kiểm trang tự mô tả, khoá truy cập, đổi bảng khi đang đọc, client Node, lô lỗi và phục hồi. Các lô nhiều cột được đối chiếu với bộ chạy Python độc lập trên CPU và GPU.
- `python bench/web_batch.py`: đo tải về từ card và tốc độ gọi thật qua HTTP.
- Máy đo: RTX 4070, driver 610.88, Windows 11; tải 8 kết nối x 20 yêu cầu x 8192 hàng, mỗi hàng 3 cột. Kết quả trong `docs/PAPER_NOTES.md`.

### Nhiều nơi gọi cùng lúc

- `python bench/net_load.py local --linux-load <tệp load dựng cho Linux>`: 1, 64, 1024 kết nối, có khoá; gọi từ chính máy này và từ một container qua mạng ảo của Docker. Kết quả: `results/net_load.md`.
- Đo qua mạng thật (cần máy thứ hai): `python bench/net_load.py serve --address <IP máy này> --kit <thư mục>`, chép thư mục sang máy kia, mở `run.cmd` (hoặc `run.sh`), gửi lại các dòng kết quả. Khoá trong tệp chạy chỉ dùng cho lần đó.
- `server/target/release/load` tự gửi khoá nếu có đặt `SYNBIT_TOKEN`.
