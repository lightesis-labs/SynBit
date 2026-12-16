# Tư vấn: nói chuyện với SynBit nhanh hơn gRPC (2026-12-14)

Đây là đề xuất, **chưa được cài đặt**. Cách dùng đường hiện có: xem
[GIAO_TIEP.md](GIAO_TIEP.md). Số đo nằm ở
[ipc_floor.md](../results/ipc_floor.md) và
[transport_split.md](../results/transport_split.md).

## Kết luận ngắn

1. Không có một giao thức tốt nhất cho mọi trường hợp. Chọn theo hai chương
   trình nằm ở đâu.
2. Nguyên tắc chung: **lời nhắn nhỏ đi một đường, dữ liệu lớn không đi theo lời
   nhắn**. Dữ liệu nằm sẵn trên card hoặc trong vùng nhớ chung; lời nhắn chỉ nói
   "dùng dữ liệu nào, làm gì".
3. SynBit hiện **không dùng gRPC**; máy chủ đang dùng HTTP gửi số dạng nhị phân.
   Thay HTTP bằng một giao thức mạng khác lợi ít. Chỗ đáng làm là đường vùng nhớ
   chung cho các chương trình cùng máy.

## Chọn đường nào

| Hai bên ở đâu | Nên dùng | Hiện trạng |
|---|---|---|
| Cùng một chương trình | Gọi thẳng thư viện, không giao thức | Đã có (Python, Node, Go) |
| Khác chương trình, cùng máy | Vùng nhớ chung + lời nhắn nhỏ | **Chưa có, đề xuất làm** |
| Khác máy | HTTP nhị phân `POST /batch`, gửi cả mảng | Đã có |
| Bên ngoài bắt buộc dùng gRPC | Cổng chuyển đổi mỏng đặt trước máy chủ | Chưa có, làm khi cần |

Gọi thẳng thường rẻ nhất: với 1 câu, Go gọi thẳng lõi mất 52–79 µs, qua máy chủ
HTTP mất 168–246 µs (`docs/PAPER_NOTES.md`, mục Go gọi thẳng lõi).

Giữa các bước tính trên card thì đừng kéo kết quả ra ngoài: dùng `--then` để nối
chương trình ngay trên card.

## Được bao nhiêu (trần lý thuyết)

Lấy "tổng thời gian HTTP chia thời gian tính" từ số đo 2026-12-13. Đây là mức
không thể vượt, mức thật sẽ thấp hơn. Máy chủ đã đổi sau lần đo đó, nên cần đo
lại trước khi quyết.

| Việc | Số hàng mỗi lần gọi | Nhanh hơn tối đa |
|---|---:|---:|
| Nhẹ (tra cứu) | 1 | ~1,9 lần |
| Nhẹ | 1.024 | ~2,8 lần |
| Nhẹ | 16.384 – 65.536 | ~4 lần |
| Nặng (quét) | 1 – 16.384 | ~1,1–1,5 lần |

Việc nặng gần như toàn bộ thời gian là tính, nên đổi đường truyền không giúp.

## Thiết kế đề xuất cho cùng máy

```mermaid
sequenceDiagram
    participant App as "Ứng dụng"
    participant Srv as "synbit-server"
    participant GPU as "Card"
    App->>Srv: "Bắt tay: phiên bản, khoá, cỡ vùng"
    Srv-->>App: "Tên vùng nhớ chung (đã ghim)"
    App->>App: "Ghi dữ liệu thẳng vào vùng"
    App->>Srv: "Đánh dấu ô đã sẵn sàng"
    Srv->>GPU: "Chép thẳng lên card, chạy"
    GPU-->>Srv: "Kết quả ghi vào vùng"
    Srv-->>App: "Đánh dấu xong"
```

- **Bắt tay một lần** qua đường ống của hệ điều hành (Linux: Unix socket). Máy
  chủ tạo vùng nhớ, đặt tên ngẫu nhiên, chỉ cho đúng người dùng mở, và ghim nó.
- **Bố cục cố định, không đóng gói dữ liệu:** phần đầu có số phiên bản; một vòng
  các ô yêu cầu (số thứ tự, số hàng, vị trí dữ liệu, phiên bản bảng, mã lỗi);
  vùng dữ liệu vào và ra. Số 32 bit little-endian như đường nhị phân hiện có.
- **Mỗi ứng dụng một vùng riêng**, một bên ghi một bên đọc.
- **Chờ kiểu lai:** quay chờ một khoảng ngắn (cấu hình được), rồi mới ngủ. Bên
  kia chỉ phải đánh thức khi bên nhận đang ngủ.
- **Gom lô giữ nguyên.** Yêu cầu nhỏ được CPU dồn vào một vùng đệm rồi chép một
  lần; chỉ mảng lớn mới cho card đọc thẳng. Ngưỡng phải đo.
- **HTTP giữ nguyên**, ứng dụng cũ không phải đổi. Không đụng định dạng chương
  trình phiên bản 2.

### Bắt buộc về an toàn

- Coi nội dung vùng chung là không tin được: máy chủ **chép phần đầu ô ra vùng
  riêng rồi mới kiểm**, để ứng dụng không đổi số giữa lúc kiểm và lúc dùng.
- Kiểm mọi vị trí và độ dài trong giới hạn vùng; kiểm biên và giới hạn vòng lặp
  của kernel vẫn bật như cũ.
- Một bên chết: đường ống đóng, máy chủ gỡ ghim và thu hồi vùng; ứng dụng nhận
  lỗi rõ ràng, không âm thầm chuyển sang đường khác.
- Đặt trần số ứng dụng và tổng bộ nhớ ghim.

### Bài kiểm phải có trước khi dùng

Đáp án giống từng bit với NumPy và đường HTTP; mảng rỗng; mảng lớn hơn một lô;
vòng đầy; phần đầu ô bị ghi rác; giết ứng dụng hoặc máy chủ giữa chừng; nhiều
ứng dụng cùng lúc; đổi bảng khi đang chạy; sai số phiên bản; sai khoá.

## Lộ trình

1. **Trên đường hiện có:** bớt chép. Một lô nhị phân đang qua nhiều vùng đệm
   (`server/src/main.rs`, `server/src/batcher.rs`, `rust/src/gpu/pipeline.rs`).
   Xem lại cả đường gửi mảng của thư viện Python. Đo lại.
2. **Bản thử vùng nhớ chung:** máy chủ Rust + một ứng dụng Python. **Chỉ giữ nếu
   nhanh hơn HTTP từ 2 lần trên việc thật** và qua hết bài kiểm trên.
3. Thêm Node và Go. Nhiều máy chỉ tính khi thật sự cần.

## Những thứ đã cân nhắc

| Phương án | Nhận xét |
|---|---|
| gRPC, Arrow Flight | Arrow Flight chạy trên gRPC; dữ liệu trên card phải chép về RAM mới gửi được. |
| Giao diện dữ liệu thiết bị của Arrow, DLPack | Chuyển con trỏ không chép, nhưng là cho các thư viện trong cùng một chương trình. |
| Chia sẻ thẳng bộ nhớ card giữa hai chương trình (CUDA IPC) | Tài liệu NVIDIA nói khác nhau về Windows và có chỗ khuyên không dùng vì chậm. Chưa thử. Để một chương trình giữ card thì không cần. |
| iceoryx2 (thư viện vùng nhớ chung có sẵn) | Có Windows (hạng hỗ trợ 2) và Python. Chưa kiểm Go, Node, và chưa kiểm việc ghim vùng của nó cho card. Đề xuất tự làm lớp nhỏ để nắm được địa chỉ vùng nhớ; đây là suy luận, chưa thử so. |
| RDMA, UCX, QUIC | Dành cho nhiều máy hoặc mạng kém; chưa cần khi chỉ một máy. |

Nguồn đã tra (đọc qua kết quả tìm kiếm ngày 2026-12-14):
[Arrow C Device](https://arrow.apache.org/docs/format/CDeviceDataInterface.html),
[Arrow Flight](https://arrow.apache.org/blog/2019/10/13/introducing-arrow-flight/),
[Dissociated IPC](https://arrow.apache.org/docs/format/DissociatedIPC.html),
[CUDA IPC](https://docs.nvidia.com/cuda/archive/13.2.1/cuda-programming-guide/04-special-topics/inter-process-communication.html),
[iceoryx2](https://docs.rs/crate/iceoryx2/latest).
