# Log và gỡ lỗi mà không làm Synbit chậm đi

Ngày 2026-12-12 tư vấn, 2026-12-13 cài đặt và đo. Mã nằm ở `synbit/diagnostics.py`, kiểm thử ở `tests/test_diagnostics.py`, số đo ở `results/diagnostics.md`.

## Ý chính: không ghi trong lúc chạy, mà **chạy lại** khi cần

Một chương trình Synbit không có tranh chấp dữ liệu thì chạy lại cùng đầu vào sẽ ra cùng kết quả. Nên không cần ghi từng bước trên GPU: chỉ cần giữ đủ dữ liệu để phát lại, rồi soi trên CPU. **Không dòng mã nào của nhân GPU (PTX, SPIR-V, CUDA C) bị đổi**, nên tốc độ chạy đúng không thể đổi.

```mermaid
flowchart TD
    A["Chạy trên GPU (không log bên trong)"] --> B{"Có lỗi?"}
    B -- "Không" --> C["Cộng bộ đếm theo lần gọi"]
    B -- "Có" --> D["Phát lại trên CPU: tìm luồng và lệnh lỗi"]
    D --> E["Ghi gói tái hiện nếu đã bật"]
    E --> F["Soi từng lệnh / tìm tranh chấp"]
```

## Hiện trạng trước khi làm (đã đọc trong mã)

- Lỗi nhân trên GPU chỉ trả **loại lỗi** (1 vượt mảng, 2 hết lượt lặp), không có luồng và lệnh.
- Chưa có hệ thống log; chỉ vài dòng in lỗi ở máy chủ Rust.

## Đã cài đặt

| Tầng | Khi nào chạy | Làm gì | Mã |
|---|---|---|---|
| 1. Bộ đếm | Mỗi lần gọi (không phải mỗi luồng) | Số lần gọi, số luồng, thời gian, số lỗi theo từng backend; `Session` có lệnh `counters` | `diagnostics.COUNTERS`, `agent.Session._call` |
| 2. Định vị lỗi | Chỉ khi có lỗi | Phát lại tối đa `SYNBIT_DEBUG_LOCATE_THREADS` luồng đầu trên bản tham chiếu Python, báo luồng và lệnh (`pc`) | `diagnostics.locate_fault`, `Fault.thread/.pc` |
| 3. Gói tái hiện | Chỉ khi lỗi và đã đặt `SYNBIT_DEBUG_DIR` | Ghi chương trình, `n`, tham số, mảng đầu vào, backend, phiên bản vào một tệp `.npz` | `diagnostics.save_bundle` |
| 4. Soi chi tiết | Người dùng gọi | `python -m synbit.diagnostics replay TỆP [--trace LUỒNG] [--races]` | `diagnostics.replay` |

Nơi đã nối vào: `Session.run` (kết quả lỗi nay có thêm `thread`, `pc`, `bundle`), `Runner.run` (Fault có chú thích luồng/lệnh), `BatchServer` (đếm lô lỗi, ghi log, gói tái hiện; số luồng chính là vị trí của yêu cầu trong lô).

Log dùng `logging` chuẩn của Python, tên `synbit`, mặc định im lặng cho đến khi ứng dụng tự bật. Thông số đều lấy từ biến môi trường: `SYNBIT_DEBUG_DIR` (không đặt = không ghi tệp), `SYNBIT_DEBUG_BUNDLE_BYTES` (mặc định 256 MiB, quá thì bỏ qua), `SYNBIT_DEBUG_KEEP` (giữ 20 tệp mới nhất), `SYNBIT_DEBUG_LOCATE_THREADS` (mặc định 65536).

## Nhãn card và số thứ tự lệnh (2026-12-13)

- **Nhãn card**: mỗi card CUDA có nhãn `gpu:<số>` (`Gpu.label`, kèm tên phần cứng `Gpu.name`). Bộ đếm, log và gói tái hiện đều ghi theo nhãn này, nên hai card không bị gộp thành một dòng. `Runner.run` ghi thêm kiểu chạy (`gpu:0/rust`), máy chủ lô ghi `serve/gpu:0`. CPU là `cpu`. `Session` luôn dùng card 0; Vulkan chưa báo số card nên chỉ có nhãn `vulkan`.
- **Số thứ tự lệnh**: mỗi lần `Runner.launch` và mỗi lần `Session._call` lấy một số từ bộ đếm chung của tiến trình (`diagnostics.next_launch`, có khóa nên không trùng giữa các luồng). Lệnh chạy bất đồng bộ, nên khi `check()` thấy lỗi thì lỗi chỉ gắn được với **khoảng** số `(đầu, cuối)` đã xếp hàng từ lần `reset_status` gần nhất, ghi ở `Fault.launches`, trong kết quả lỗi (`launches`, `device`) và trong gói tái hiện. Xếp một lệnh rồi chờ ngay thì khoảng chỉ có một số, tức chính xác.
- Gói cũ (trước khi có hai trường này) vẫn phát lại được.
- Chi phí số thứ tự: một lần `next_launch` ≈ 0,095 µs (nhỏ nhất của 5 lượt × 200 000 lần, `timeit`, Python 3.14.5, Windows 11). Mới đo riêng hàm này, chưa đo cả đường chạy bật/tắt.
- Chưa thử với máy có từ hai card thật (máy này chỉ có một); nhãn được kiểm bằng kiểm thử đơn vị.

## Kết quả đo (xem `results/diagnostics.md`)

- Bộ đếm tốn khoảng **1 µs mỗi lần gọi**; so sánh bật/tắt bộ đếm cho kết quả nằm trong khoảng dao động của máy (có lần bản bật còn nhanh hơn), nên chưa phân biệt được với nhiễu.
- Đường lỗi (chỉ trả một lần): định vị 65536 luồng với nhân 1 lệnh ≈ 0,2 s; ghi gói 64 MiB ≈ 0,15 s.
- Thử thật trên CUDA: lỗi vượt mảng ở luồng 5 báo đúng "thread 5, pc 0" và có tệp gói.

## Giới hạn cần biết

- Hai luồng lỗi khác loại: GPU trả mã lớn nhất, CPU dừng ở luồng đầu tiên; hai bên có thể báo khác loại. Thông điệp gốc của GPU được giữ nguyên.
- Chương trình có tranh chấp dữ liệu: phát lại tuần tự có thể không tái hiện lỗi. Khi đó kết quả ghi rõ "không tái hiện được" và dùng `--races`.
- Chỉ kiểm tra `SYNBIT_DEBUG_LOCATE_THREADS` luồng đầu; lỗi ở luồng sau đó sẽ không được định vị (vẫn có gói tái hiện để phát lại đầy đủ bằng lệnh `replay`, chậm nhưng chắc).
- Bản Python tham chiếu chậm (vài µs mỗi lệnh mỗi luồng): nhân dài hay `n` lớn thì định vị lâu hơn số đo ở trên.
- Gói tái hiện chứa dữ liệu thật của người dùng, nên mặc định tắt.
- **Chưa làm**: máy chủ Rust (`server/`) vẫn chỉ in một dòng lỗi qua `eprintln!`, và `synbit/batch.py` (`BatchRunner`) chưa nối vào; phiên khác đang giữ thư mục `server/`. Vulkan qua `Session` đã nằm trong đường nối chung của `Session._call`, nhưng chưa thử trên máy này.
