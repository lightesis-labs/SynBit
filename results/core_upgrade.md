# Nâng cấp cơ chế nền của lõi Rust (2026-12-13)

Bốn thay đổi ở tầng dưới cùng của SynBit. Kiểm thử: `tests/test_core_upgrade.py`
(so mọi kết quả với bản tham chiếu Python `synbit/cpu_ref.py` trên cả ba đường CPU, CUDA, Vulkan).

## 1. Truyền mảng thẳng bằng con trỏ (không đổi sang chữ)

- **Trước:** `rust_core.run` đổi mọi mảng thành danh sách số dạng chữ (JSON), Rust đọc lại,
  chạy xong lại đổi kết quả thành chữ. 4 triệu số mất nhiều giây chỉ cho việc đổi qua lại.
- **Sau:** lối vào mới `synbit_run` (trong `rust/src/lib.rs`): chỉ chương trình và vài số vô hướng
  đi dạng chữ; mảng được Rust đọc/ghi thẳng trên bộ nhớ NumPy của người gọi, kết quả ghi vào một
  mảng `out` có sẵn. `cpu::run_into`, `gpu::run_into` nhận lát cắt (`&mut [u32]`) thay vì `Vec`.
- Mảng không liền mạch (ví dụ `a[::2]`) hoặc hai đối số trỏ chung bộ nhớ: Python tự chép ra bản
  riêng rồi ghi lại theo thứ tự đối số, giống hệt cách cũ (đối số sau thắng). Lý do: Rust mượn
  mỗi mảng để ghi, hai mảng chồng nhau là lỗi bộ nhớ.
- Đường JSON cũ (`request("cpu"|"gpu"|"vulkan", ...)`) vẫn còn cho công cụ dòng lệnh và kiểm tra.

## 2. Giữ ngữ cảnh CUDA giữa các lần gọi

- **Trước:** mỗi lần gọi tạo một ngữ cảnh CUDA mới, dịch lại PTX, cấp phát lại bộ nhớ, rồi huỷ
  hết: ~200–400 ms cho mỗi lần gọi dù chỉ 1024 số.
- **Sau:** mỗi card giữ một ngữ cảnh riêng (không dùng ngữ cảnh chính, để lỗi của SynBit không làm
  hỏng thư viện khác trong cùng tiến trình), kèm các kernel đã dịch (tối đa 256, quá thì gỡ hết)
  và các vùng nhớ dùng lại khi đủ lớn. Giữa hai lần gọi ngữ cảnh không gắn với luồng nào; mỗi lần
  gọi gắn vào luồng đang gọi dưới một khoá (`cuCtxPushCurrent`/`Pop`), nên gọi từ nhiều luồng an toàn.
- Lỗi của chương trình (vượt chỉ số, hết lượt lặp) không làm hỏng ngữ cảnh nên giữ lại; lỗi của
  trình điều khiển (thông báo bắt đầu bằng "CUDA error") thì huỷ ngữ cảnh, lần sau tạo lại.
- Vẫn giữ quy tắc: chương trình có bước nhảy không lồng nhau được nạp với mức tối ưu 0
  (lỗi dịch của ptxas 610.88), vì việc dịch vẫn đi qua `Kernel::load`.

## 3. Vulkan dùng phiên giữ sẵn

- `rust_core.run(..., backend="vulkan")` giờ dùng một `vulkan::Resident` giữ sẵn cho mỗi card
  (code nằm ở `lib.rs`, không sửa `vulkan.rs`): bộ đệm cùng cỡ được dùng lại, kernel dựng một lần.
  Mọi lỗi làm phiên bị bỏ và mở lại ở lần sau, nên không để lại trạng thái hỏng.
- `rust_core.run_timed` vẫn dùng phiên một lần (có đo giờ trên card) như cũ, vì các bài đo cũ
  cần số `kernel_ms`.

## 4. Nới giới hạn thanh ghi: nạp hằng số ngay chỗ dùng

- **Trước:** mọi hằng số được nạp vào thanh ghi ở đầu chương trình và giữ suốt, nên kernel có
  nhiều hằng số (ví dụ 84 phép nhân/cộng với hằng khác nhau) báo "kernel needs too many registers"
  (tối đa 64) dù chỉ cần vài giá trị cùng lúc.
- **Sau:** nếu sau khi gộp thanh ghi vẫn quá 64, trình biên dịch dựng lại thân chương trình với một
  lệnh `CONST` vào thanh ghi tạm ngay trước mỗi lệnh dùng hằng, rồi gộp thanh ghi lần nữa. Bước
  nhảy được trỏ vào lệnh nạp đầu tiên của đích. Ví dụ trên: 168 hằng số, còn **3 thanh ghi**.
- Kernel vừa sẵn trong 64 thanh ghi không đổi (vẫn nạp hằng ở đầu), nên ảnh bitmap cũ và kết quả
  cũ giữ nguyên. Không đổi định dạng bitmap.
- Làm giống hệt ở cả hai trình biên dịch (`rust/src/compiler.rs` và `synbit/compiler.py`,
  hàm `constants_at_use`); kiểm thử đòi hai bên cho ra chương trình y hệt.

## 5. Lệnh SQRT (căn bậc hai, opcode 45, ảnh bitmap phiên bản 4)

- `sqrt(x)` với số f32 cho kết quả làm tròn đúng theo IEEE, kể cả số rất nhỏ (subnormal), ±0, vô cực;
  mọi kết quả NaN là một NaN chuẩn `0x7FC00000`, giống nhau trên CPU, CUDA (`sqrt.rn.f32`, không
  `.ftz`), Vulkan (tự tính bằng số nguyên trong SPIR-V để không phụ thuộc độ chính xác của driver).
- Bản tham chiếu Python tính căn bằng f64 rồi làm tròn về f32: đúng tuyệt đối vì 53 ≥ 2·24 + 2 bit.
- Chương trình có SQRT được ghi ảnh phiên bản 4; ảnh ghi phiên bản 2/3 mà chứa SQRT bị từ chối.
  Chương trình không dùng SQRT vẫn ghi phiên bản 2/3 như cũ (giữ tương thích).

## Số đo (Windows 11, RTX 4070, driver 610.88, Python 3.14)

Lệnh: `python bench/core_upgrade_bench.py rust/target/release/synbit_core.baseline.dll 5`
(bản `baseline` là thư viện dựng trước nâng cấp). Kernel `a[i] = a[i]*k + 1; return a[i] ^ i`.
Mỗi ô là trung vị ms của cả lời gọi từ Python (gồm chép dữ liệu), bỏ lượt khởi động; kết quả
hai đường được so khớp từng số. Số liệu đầy đủ: `results/core_upgrade.json`.

| Đường | n | Cũ (ms) | Mới (ms) | Nhanh hơn |
|---|---:|---:|---:|---:|
| CPU | 1 024 | 0,31 | 0,04 | ×8 |
| CPU | 4 194 304 | 12 145 | 101 | ×120 |
| CUDA | 1 024 | 284 | 0,22 | ×1 300 |
| CUDA | 65 536 | 316 | 2,1 | ×149 |
| CUDA | 4 194 304 | 7 896 | 36 | ×218 |
| Vulkan | 1 024 | 32 | 5,2 | ×6 |
| Vulkan | 4 194 304 | 6 690 | 68 | ×99 |

Ghi chú: số "cũ" dao động 1,5–2 lần giữa các lần chạy trên máy này (lần chạy đầu CUDA 1 024 số
mất 399 ms). Vulkan mới vẫn ~5 ms mỗi lời gọi nhỏ vì mỗi lần chép lên, chạy, chép về đều chờ card.

## Chạy trên Linux (WSL2 Ubuntu 24.04, cùng máy)

- Dựng: Rust 1.100.1 + gcc 13.3 trong Ubuntu (`cargo build --release` ở một thư mục Linux riêng,
  chép `rust/src` sang, vì dựng thẳng trên ổ `/mnt/h` chậm và đụng thư mục `target` của Windows).
  Chạy: `SYNBIT_CORE_LIBRARY=~/synbit-build/target/release/libsynbit_core.so python3 -m unittest ...`
  (Python 3.12, NumPy 1.26.4).
- CUDA đi qua `libcuda.so.1` của WSL (phần trình điều khiển chạy trong Linux bản 610.57.01, card
  vẫn là RTX 4070 với driver Windows 610.88). Vulkan trong WSL **không có** driver NVIDIA, chỉ có
  Mesa llvmpipe 25.2.8 (Vulkan chạy bằng CPU, LLVM 20.1.2) — một bản Vulkan hoàn toàn khác.
- Kết quả: `tests/test_core_upgrade.py` 11/11 đạt, gồm căn bậc hai đúng từng bit trên llvmpipe.
  `test_rust_core` 21/22, `test_atomic` 5/10, `test_registers` 4/4: mọi lỗi đều là
  "NVRTC not found" của đường CUDA cũ viết bằng Python (cần gói `nvidia-cuda-nvrtc-cu12`, chưa cài
  vì Ubuntu này không có pip), không phải lỗi của lõi Rust.
- Số đo đường mới trên Linux (`SYNBIT_BENCH_OUT=core_upgrade_linux.json python3
  bench/core_upgrade_bench.py - 5`, ms): CPU 0,04 / 1,46 / 18,9 / 78,9; CUDA 0,40 / 0,57 / 3,26 /
  **12,8**; Vulkan-llvmpipe 0,39 / 0,51 / 5,27 / 18,1 (n = 1K / 64K / 1M / 4M). CUDA 4M số trên
  Linux nhanh hơn Windows (36 ms), có thể do chép bộ nhớ thường qua PCIe ở chế độ WDDM của Windows
  chậm hơn; chưa đo tách riêng. Số đầy đủ: `results/core_upgrade_linux.json`.
- Chưa thử: Linux chạy thật (không qua WSL), driver Vulkan của NVIDIA trên Linux, card AMD/Intel.

## Cách dựng lại thư viện khi đang có chương trình khác mở nó (Windows)

Windows không cho ghi đè tệp `.dll` đang được nạp, nhưng cho đổi tên. Đổi tên tệp cũ thành
`synbit_core.prev-<giờ>.dll` rồi chạy `python -m synbit.rust_core build`.
