# Dùng SynBit từ Go: gọi thẳng lõi trong ứng dụng

Gói `synbit/core` (thư mục `go/core/`) cho ứng dụng Go nạp thẳng lõi Rust
(`synbit_core.dll` / `libsynbit_core.so`) và chạy ngay trong tiến trình của mình:
không máy chủ, không mạng, không Python lúc chạy. Cách gọi qua máy chủ vẫn còn,
xem [GIAO_TIEP.md](GIAO_TIEP.md).

## Chuẩn bị

1. Dựng lõi một lần: `cd rust && cargo build --release`.
2. Biên dịch hàm tính thành tệp chương trình (bằng Python hoặc TypeScript), ví dụ:

   ```python
   from synbit import compile_source, encode
   open("gather.synbit", "wb").write(encode(compile_source(source)))
   ```

3. Trong Go, đưa đường dẫn thư viện lõi cho `core.Open(path)` hoặc đặt biến môi
   trường `SYNBIT_CORE_LIBRARY`.

Windows không cần trình biên dịch C. Linux và macOS cần `cgo` (`CGO_ENABLED=1`,
có gcc/clang); tắt `cgo` thì vẫn dựng được nhưng `Open` báo lỗi rõ ràng.

## Hai cách chạy

| | `Library.Run` | `Session` |
|---|---|---|
| Nơi chạy | `core.CPU`, `core.CUDA`, `core.Vulkan` | `core.CUDA` (card NVIDIA), `core.Vulkan` |
| Dữ liệu lớn | chép lên card ở mỗi lần gọi | nằm sẵn trên card |
| Hợp với | dữ liệu đổi hết mỗi lần, hoặc máy không có card | bảng lớn ít đổi, câu hỏi nhỏ liên tục |

```go
lib, err := core.Open("")                       // $SYNBIT_CORE_LIBRARY
p, err := lib.LoadProgramFile("gather.synbit")  // k(t, table, idx) = table[idx[t]]*3 + t

// Một lần chạy
out := make([]int32, len(idx))
err = lib.Run(p, core.CUDA, 0, nil, [][]uint32{core.Words(table), core.Words(idx)}, core.Words(out))

// Giữ bảng trên card
s, err := lib.OpenSession(core.CUDA, 0)      // hoặc core.Vulkan; 0 là card đầu
defer s.Close()
dTable, err := s.Upload(core.Words(table))      // chép một lần
dIdx, err := s.Upload(core.Words(idx))
dOut := s.Output()
for {
    // nhận câu hỏi mới vào idx ...
    err = s.Write(dIdx, core.Words(idx))
    err = s.Run(p, len(idx), nil, []*core.Buffer{dTable, dIdx}, dOut)
    err = s.Download(dOut, core.Words(out[:dOut.Words()]))
}
```

- Mảng là `[]uint32`; `core.Words` nhìn `[]int32`/`[]float32` thành dạng đó mà
  không chép. Tham số đơn dùng `core.F32`, `core.I32`.
- `Queue` ghi lệnh chạy mà chưa chờ; `Flush`, `Download` hoặc `Write` chờ và báo
  lỗi của cả loạt.
- Lỗi khi chạy (chỉ số ngoài mảng, hết hạn mức vòng lặp, tệp chương trình hỏng)
  trả về `*core.Error`; lần chạy lỗi không để lại kết quả trong `dOut`.
- Hai phiên CUDA và Vulkan dùng giống hệt nhau và cho cùng kết quả.
- Lần chạy 0 luồng không chạy gì; `dOut` thành rỗng.
- Mảng kết quả không được đồng thời là mảng tham số. Hai mảng tham số chồng lên nhau bị từ chối.
- Mỗi `Buffer` chỉ dùng được với phiên đã tạo ra nó; đưa sang phiên khác bị báo lỗi. `Library` và `Session` dùng được từ
  nhiều goroutine; các lệnh trên một `Session` chạy lần lượt.

## Sắp xếp, gom nhóm, ghép bảng ngay trên card

`Session` làm được các thao tác bảng mà không chép dữ liệu về máy; kết quả là
mảng mới trên card, dùng tiếp cho lệnh sau:

```go
groups, err := s.GroupBy(dShop, core.Int32, dMoney, core.Int32, core.Add)
order, err := s.Argsort(groups.Add, core.Int32, true) // true: giảm dần
best, err := s.Take(groups.Key, order, nil)
```

| Lệnh | Trả về |
|---|---|
| `Sort`, `Argsort` | giá trị đã sắp, hoặc số thứ tự dòng (giữ thứ tự cũ khi bằng nhau) |
| `Take(values, rows, fill)` | `values[rows]`; `fill` khác `nil` thay cho dòng âm |
| `GroupBy` | `Key`, `Count` và `Add`/`Min`/`Max` đã yêu cầu |
| `Join(left, right, kind, keepLeft)` | số dòng hai bên; dòng trái không khớp có dòng phải -1 |

- Kiểu phần tử (`core.Int32`, `core.Uint32`, `core.Float32`) do nơi gọi nói ra.
- Gọi `Free` cho mảng kết quả khi không dùng nữa; `Close` giải phóng tất cả.
- Lệnh bị từ chối (chỉ số ngoài mảng, ghép ra quá một tỷ dòng) trả lỗi và phiên
  vẫn dùng tiếp được.

## Đã kiểm chứng

- Windows 11, RTX 4070 (driver 610.88): các bài trong `go/core/core_test.go` đạt
  (CPU, CUDA, Vulkan; phép f32 trùng từng bit với Go; lỗi ngoài mảng; lật từng
  byte tệp chương trình; 32 goroutine; bảng giữ trên card bằng cả hai loại phiên).
- Linux (container `golang:1.22` trong WSL2, `--gpus all`): CPU và CUDA đạt, kể cả
  phiên CUDA và bộ dò tranh chấp (`-race`); phần Vulkan bỏ qua vì ảnh không có Vulkan.
- Sắp xếp, gom nhóm, ghép bảng (`go/core/tables_test.go`, 2026-12-14): đạt trên
  CUDA trong container Linux `golang:1.22` kèm `-race`. Chưa chạy từ Go trên
  Windows hoặc Vulkan (phần lõi Vulkan được kiểm thử từ Python và Node.js).
- Chưa chạy thử trên macOS, máy Linux thật, máy tại biên ARM.

```powershell
cd go
go test -p 1 ./...
# máy không có card:  $env:SYNBIT_TEST_BACKENDS = "cpu"
```

## Docker: Alpine và Debian

Thử ngày 2026-12-13 trên Docker Desktop (WSL2), RTX 4070, chạy `go/core`:

| Ảnh nền | CPU | Card NVIDIA (`--gpus all`) |
|---|---|---|
| Debian (`golang:1.22`) | đạt | đạt (bài tra bảng) |
| Alpine (`golang:1.22-alpine`, cần `build-base`) | đạt | **không chạy được**, kể cả khi thêm `gcompat` (`CUDA error 100`) |

Alpine dùng thư viện C tên `musl`, còn thư viện của NVIDIA làm cho `glibc`.
Ngoài ra trên `musl`, lệnh dựng mặc định **bỏ qua thư viện lõi** (chỉ cảnh báo
`dropping unsupported crate type cdylib`, vẫn báo thành công). Phải dựng bằng:

```sh
RUSTFLAGS="-C target-feature=-crt-static" cargo build --release --lib
```

Dùng card NVIDIA thì chọn ảnh Debian hoặc Ubuntu. Vulkan trên Alpine (card
Intel/AMD với driver Mesa) chưa thử; ảnh thử không cài sẵn `libvulkan`.

## Tốc độ đo được

Bảng 1.048.576 số nguyên, mỗi lần gửi một loạt chỉ số và nhận đáp án
(`out[t] = table[idx[t]]*3 + t`). Trung vị thời gian một lần gọi, đơn vị phần
triệu giây (µs), khoảng của 3 lượt chạy (card rảnh ở lượt cuối); càng nhỏ càng nhanh.

| Cách gọi | 1 câu | 1.024 câu | 16.384 câu |
|---|---:|---:|---:|
| `Session` CUDA, bảng nằm trên card | 52–79 | 52–80 | 157–184 |
| `Session` Vulkan, bảng nằm trên card | 189–262 | 206–281 | 348–376 |
| `Run` CUDA, gửi lại bảng mỗi lần | 802–920 | 585–884 | 787–1127 |
| `Run` Vulkan, gửi lại bảng mỗi lần | 1127–1649 | 1332–1862 | 1310–2255 |
| Qua `synbit-server` (CUDA, bảng nằm trên card) | 168–246 | 331–423 | 720–1185 |
| `Run` CPU | dưới 30 | 26–52 | 589–765 |

Đọc đúng bảng này:

- `Session` CUDA là cách gọi card nhanh nhất: nhanh hơn máy chủ khoảng 3–6 lần và
  nhanh hơn gửi lại bảng mỗi lần khoảng 5–16 lần.
- Việc tra bảng này quá nhẹ so với card: với loạt nhỏ, CPU nhanh hơn mọi cách
  trên card. Card chỉ đáng khi mỗi câu tốn nhiều phép tính.
- Số tuyệt đối dao động theo lúc đo (máy còn việc khác); so các dòng trong cùng
  một lượt.

Cách đo lại:

```powershell
cd go
go run ./cmd/corebench -core ../rust/target/release/synbit_core.dll -server ../server/target/release/synbit-server.exe
```

## Chưa làm

- Gói `core` chưa tự đóng gói thư viện lõi; phải phát hành kèm tệp `.dll`/`.so`.
  Trên Linux có thể dùng ảnh Docker đã kèm lõi: [DOCKER.md](DOCKER.md).
