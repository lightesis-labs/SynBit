# SynBit chạy CPU bằng ISPC so với Rust (cùng môi trường)

Đo ngày 14/12/2026. Mã: `bench/benchgame/ispc_vs_rust.py`. Cùng ảnh Docker `synbit-benchgame` (Debian 12, WSL2, 16 luồng,
i5-13600K) như `results/benchgame.md`. Rust là chương trình chính thức của Benchmarks Game (`-C target-cpu=native`).
SynBit chạy bằng `--backend cpu` với ISPC 1.32.0 (bản Linux, tải từ trang phát hành, đặt bằng `SYNBIT_ISPC`).
Tính giờ cả tiến trình, trung vị 5 lần; mã ISPC đã dịch được lưu sẵn (lần đầu ghi riêng).

| Bài (cỡ) | Rust | SynBit + ISPC (lần đầu) | SynBit + ISPC (lần sau) | Rust nhanh hơn | Kết quả |
|---|---|---|---|---|---|
| mandelbrot (16000) | 0,156 s | 1,17 s | 1,02 s | 6,6 lần | lệch vài điểm ảnh (f32 so với f64) |
| spectral-norm (5500) | 0,141 s | 1,20 s | 0,80 s | 5,7 lần | lệch ở chữ số thứ 8 (f32 so với f64) |
| fannkuch-redux (12) | 0,79 s | 6,50 s | 6,31 s | 8,0 lần | trùng khớp |

- **So với bộ chạy CPU cũ của SynBit** (`results/benchgame.md`): mandelbrot 31,5 → 1,0 s, spectral-norm 6,0 → 0,8 s,
  fannkuch-redux 244 → 6,3 s, tức nhanh hơn khoảng 30, 7 và 39 lần.
- **Phần chạy kernel chiếm gần hết:** khởi động khoảng 2 ms, dịch chương trình 9–25 ms; kernel 0,83 / 0,84 / 6,5 s.
- **Kết luận:** ISPC đưa CPU của SynBit về cỡ 6–8 lần chậm hơn Rust (trước đó 30–290 lần). Chưa ngang Rust.
  Một phần khoảng cách là thuật toán: Rust dùng bản chính thức (f64, xử lý theo nhóm điểm, dừng sớm theo nhóm),
  SynBit chạy chương trình đơn giản viết theo từng luồng, f32. Phần còn lại là chất lượng mã dịch (xem `experiments/cpu_native`).
- **Lưu ý:** card (xem `results/benchgame.md`) vẫn nhanh hơn: fannkuch-redux 0,52 s, mandelbrot 0,27 s.

## Chia việc: số miếng mỗi luồng (đo 14/12/2026, Linux, cùng ảnh)

Cả tiến trình, trung vị 10 lần xen kẽ, đầu ra giống từng bit giữa các cách chia. Mã: `bench/benchgame/ispc_chunks.py` (đặt `ispc_cpu.CHUNKS_PER_WORKER` trước khi chạy bài).

| Số miếng mỗi luồng | mandelbrot-16000 | spectral-norm-5500 | fannkuch-12 |
|---|---|---|---|
| 64 (cũ) | 0,980 s | 0,822 s | 6,345 s |
| **16 (đã chọn)** | 0,971 s | 0,534 s | 6,426 s |
| 4 | 0,999 s | 0,393 s | 6,896 s |

Chọn 16: spectral-norm nhanh hơn 1,5 lần, hai bài kia gần như không đổi (±1%). 4 tốt hơn nữa cho spectral-norm nhưng fannkuch chậm 9% vì
các miếng quá to không chia đều cho luồng nhanh và luồng chậm. Nguyên nhân thật của lợi ích (chuyển quyền khóa của Python giữa các luồng,
hay phí lấy việc mỗi miếng) chưa được tách riêng.

### Luồng phụ dựng bằng `_thread` (14/12/2026, cùng cách đo)

Dựng luồng phụ bằng `_thread.start_new_thread` thay cho `threading.Thread` (không chờ luồng báo đã chạy; luồng tự thoát xong việc, không còn luồng nào sau lần chạy).
Số miếng 64 / 16 / 4 mỗi luồng: mandelbrot 1,028 / 0,994 / 1,102 s; spectral-norm 0,781 / 0,485 / 0,379 s; fannkuch 6,544 / 6,625 / 7,097 s.
Spectral-norm ở 16 miếng: 0,534 → 0,485 s (9%); hai bài kia trong sai số. Đo riêng (Windows, kernel nhỏ 5500 luồng): phí một lần gọi 2,26 → 1,6 ms ở 16 luồng.
**Phát hiện:** phí còn lại tăng theo số miếng (khoảng 6 µs mỗi miếng: gọi hàm ctypes và kiểm tra bằng Python), chứ không do dựng luồng:
1 / 8 / 16 luồng ứng 16 / 115 / 230 miếng và 0,28 / 0,91 / 1,6 ms. Đó là lý do miếng to hơn nhanh hơn ở spectral-norm.

## Viết lại ba bài theo cách bản Rust làm (14/12/2026)

Chỉ đổi mã chương trình thử (`bench/benchgame/synbit/`), không đổi SynBit. Đầu ra **giống hệt bản cũ** (mandelbrot so
sha1 ở cỡ 3–4000, fannkuch so đáp số, spectral-norm so từng bit vector ở cỡ 1–5500; CPU có ISPC, CUDA, Vulkan; so
thêm bộ chạy CPU không ISPC ở một cỡ mỗi bài).

- **mandelbrot:** 8 điểm của một byte chạy cùng nhau, 4 vòng mới hỏi một lần xem cả 8 đã thoát chưa (không hỏi nếu byte
  trước còn điểm nằm trong tập).
- **fannkuch-redux:** đảo và xoay hoán vị bằng dịch bit trên hai số 32 bit, số phép cố định (thay cho vòng đổi chỗ
  từng cặp); đóng vai lệnh đảo byte `pshufb` của bản Rust.
- **spectral-norm:** trên CPU mỗi luồng cộng 2 hàng xen kẽ; trên card vẫn 1 hàng (2 hàng làm card chậm 1,5 lần).

Linux, ảnh `synbit-benchgame`, cả tiến trình, trung vị 9 lần xen kẽ. Máy lúc đo có một container khác dùng khoảng
0,5–1,2 nhân, nên số tuyệt đối cao hơn bảng trên; so trong cùng hàng.

**Số SynBit trong bảng này cao hơn thật:** mã SynBit được gắn từ ổ Windows vào container, còn chương trình Rust nằm
sẵn trong ảnh, nên chỉ phía SynBit trả phí đọc tệp chậm. Chép mã vào ổ của container thì cùng bản mã spectral-norm
chạy 0,44 s thay vì 0,875 s. Dùng bảng ở mục dưới để so với Rust.

| Bài (cỡ) | Rust | CPU + ISPC: cũ → mới | Rust nhanh hơn: cũ → mới | Card: cũ → mới |
|---|---|---|---|---|
| mandelbrot (16000) | 0,188 s | 1,135 → 0,836 s | 6,0 → 4,4 lần | 0,392 → 0,387 s |
| spectral-norm (5500) | 0,213 s | 0,999 → 0,875 s | 4,7 → 4,1 lần | 0,648 → 0,537 s |
| fannkuch-redux (12) | 1,032 s | 8,044 → 1,797 s | 7,8 → 1,7 lần | 0,745 → 0,499 s |

- **Bộ chạy CPU không ISPC cũng nhanh hơn** (Windows): mandelbrot-4000 1,36 → 0,70 s, fannkuch-10 0,99 → 0,24 s.
- **Số hàng mỗi luồng** (spectral-norm, chỉ phần tính, Linux): 1 / 2 / 4 hàng = 0,40 / 0,35 / 0,38 s. Lợi nhỏ (12%).
- Hai nghi vấn về phần còn cách Rust đã được đo, xem mục dưới.

## Đổi NaN đúng chỗ và chia miếng theo tốc độ (14/12/2026)

Đổi trong SynBit, kết quả không đổi từng bit.

1. **Đổi NaN chỉ khi bit được đọc** (`synbit/ispc_translate.py`, `_not_floats`). Trước đây sau mỗi phép cộng, trừ,
   nhân, chia số thực đều kiểm và đổi NaN về `0x7FFFFFFF`. Nay biến chỉ chứa kết quả số thực thì đổi ở nơi bit
   lộ ra (ghi mảng, trả về, phép bit, đổi dấu, chỉ số). Phép số thực, so sánh, đổi sang số nguyên và căn bậc hai cho
   cùng kết quả với NaN nào cũng được.
2. **Chia miếng theo tốc độ đo được** (`synbit/ispc_cpu.py`, `_each`). Gọi luồng phụ sớm hơn khi phần còn lại dài;
   lần chạy nhanh thì gộp miếng cho đủ khoảng 0,2 ms, nhưng vẫn ít nhất 4 miếng mỗi luồng.

Linux, ảnh `synbit-benchgame`, mã chép vào ổ của container, cả tiến trình, trung vị 15 lần xen kẽ, máy Windows tải
30–50%:

| Bài (cỡ) | Rust | CPU: trước → sau | Rust nhanh hơn: trước → sau | Card (RTX 4070) |
|---|---|---|---|---|
| mandelbrot (16000) | 0,181 s | 0,719 → 0,345 s | 4,0 → 1,9 lần | 0,306 s |
| spectral-norm (5500) | 0,141 s | 0,443 → 0,258 s | 3,1 → 1,8 lần | 0,300 s |
| fannkuch-redux (12) | 0,809 s | 1,426 → 1,441 s | 1,8 → 1,8 lần | 0,312 s |

- **Phần của từng thay đổi.** Chỉ đổi NaN (cả tiến trình, 9 lần): mandelbrot 0,872 → 0,438 s; spectral-norm và
  fannkuch không đổi đáng kể. Chỉ chia miếng (phần tính, 15 lần): spectral-norm 304 → 218 ms; hai bài kia trong sai số.
- **Đầu ra:** bản cũ, bản mới và card giống hệt nhau; mandelbrot và spectral-norm khác Rust do f32 (5426/256 triệu điểm
  ảnh; chữ số thứ 8).
- **Kết quả âm tính** (Windows, 1 luồng, chỉ phần tính): đọc một lần khi 8 làn cùng chỉ số không nhanh hơn
  (spectral-norm 22,9 → 23,0 ms), fannkuch chậm đi (79 → 101 ms). Bỏ đếm vòng lặp hầu như không lợi (vẫn giữ).
- **Chưa đo:** phí đổi NaN trên CUDA và Vulkan.

## Chia miếng việc bằng mã máy thay vì Python (15/12/2026) — lợi ít

Ý định: mỗi miếng việc tốn ~6 µs để gọi hàm từ Python (ctypes), nên chuyển cả vòng "lấy miếng kế tiếp, chạy" xuống mã ISPC
(`drain` trong `synbit/ispc_cpu.py`, bộ đếm chung bằng `atomic_add_global`), cho phép miếng nhỏ hơn (64 miếng mỗi luồng thay vì 16).
Kết quả vẫn giống từng bit (kiểm bằng `tests/test_ispc_cpu.py`, thêm ca ép luồng phụ chạy ngay, lỗi giữa chừng, 1–100000 miếng mỗi luồng).

Đo trên máy Windows (i5-13600K, 20 luồng, **không phải** ảnh Docker của các bảng trên; số tuyệt đối thấp hơn), trung vị 7 lần xen kẽ,
mã `bench/benchgame/ispc_drain.py`. Cột "kernel" là thời gian `synbit.run` do chính chương trình báo (`--times`), bỏ phần khởi động Python (~0,16 s).

| Bài | Python gọi 16 miếng/luồng (cũ) | mã máy 16 | mã máy 64 | mã máy 256 |
|---|---|---|---|---|
| mandelbrot-16000, kernel | 266 ms | 253 | **246** | 250 |
| spectral-norm-5500, kernel | 190 ms | 183 | **170** | 179 |
| fannkuch-12, kernel | 1362 ms | 1294 | **1269** | 1287 |

- **Lợi chỉ khoảng 3–11% thời gian kernel (cả tiến trình 0–5%)**, nhỏ hơn nhiều so với dự đoán. Phí 6 µs/miếng không phải chỗ nghẽn chính ở các bài này.
- Đã giữ (mặc định 64 miếng/luồng) vì kết quả giống, không chậm hơn bài nào. `NATIVE_DRAIN = False` quay về cách cũ để đo so.
- **Chưa đo trong ảnh Docker** (ảnh không có ISPC Linux sẵn); khoảng cách với Rust ở bảng đầu trang chưa được đo lại.
- Hướng còn lại để rút khoảng cách với Rust nằm ở chất lượng mã ISPC sinh ra (xem `experiments/cpu_native/README.md`), không phải ở phí gọi.

## Hai phí mở chương trình ở đường CPU (15/12/2026)

Đo lần tính đầu trong một tiến trình: 241–374 ms cho mandelbrot-16000, các lần sau 110–150 ms. Hồ sơ `cProfile` chỉ ra hai việc lặp lại mỗi lần mở chương trình, dù mã ISPC đã lưu sẵn:

1. `platform.machine()` trên Windows từ Python 3.12 hỏi WMI: 35–110 ms. Thay bằng `sysconfig.get_platform()` (Linux giữ nguyên).
2. Dịch chương trình sang ISPC chỉ để tính khóa tìm trong bộ lưu: 78–88 ms (đo không kèm hồ sơ). Nay khóa tính từ chính chương trình và mã của bộ dịch (`_translator_digest`), chỉ dịch khi chưa có bản lưu.

Máy Windows i5-13600K (20 luồng), Python 3.14.5, ISPC 1.32.0, tải máy khoảng 17%, trước và sau xen kẽ, trung vị 9 lần, cả tiến trình; Rust là chương trình chính thức dịch trên **cùng máy** bằng `stable-x86_64-pc-windows-gnu`, `-C target-cpu=native`. Đầu ra trước và sau giống từng byte.

| Bài (cỡ) | Rust | SynBit CPU trước → sau | Rust nhanh hơn: trước → sau |
|---|---|---|---|
| mandelbrot (16000) | 234 ms | 525 → 386 ms | 2,2 → 1,6 lần |
| spectral-norm (5500) | 109 ms | 316 → 275 ms | 2,9 → 2,5 lần |
| fannkuch-redux (12) | 778 ms | 1403 → 1266 ms | 1,8 → 1,6 lần |

Phần còn lại (một lượt đo tách riêng): mở Python và nạp NumPy khoảng 130 ms mỗi tiến trình (chương trình chạy lâu chỉ trả một lần); dịch mã SynBit 7–31 ms; riêng phần tính mandelbrot 121 ms, spectral-norm 124 ms, fannkuch 1094 ms, so với cả tiến trình Rust ở lượt đó 141 / 112 / 784 ms. Tức chỉ fannkuch còn chậm hơn rõ ở phần tính; bản Rust dùng lệnh đảo byte `pshufb` mà SynBit chưa có.

## Lệnh đảo byte cho fannkuch: không làm (15/12/2026, kết quả âm)

- **ISPC đã tự dùng lệnh đảo byte.** Mã máy của kernel fannkuch (`ispc --emit-asm`, cờ và đích như lúc chạy) có 12 lệnh `vpshufb`: LLVM nhận ra cách đảo byte viết bằng dịch bit. Thêm opcode đảo byte 32 bit không rút ngắn được đường CPU. Còn `pshufb` của bản Rust xáo cả 16 byte một lần; thanh ghi SynBit là 32 bit nên muốn tương đương phải có kiểu vector 128 bit.
- **Chỗ tốn là các làn chờ nhau.** Mô phỏng bằng NumPy trên 1,6 triệu hoán vị lấy mẫu (N=12, seed 1): trung bình 7,85 lần lật, làn lâu nhất trong 8 làn 19,01 lần, tức các làn chỉ bận 41%.
- **Đã thử gộp hai vòng lặp** (làn xong sớm sang ngay hoán vị kế tiếp, lật 1 / 2 / 4 / 8 bước rồi mới kiểm): phần tính N=12 là 1643 / 1586 / 1274 / 1259 ms so với 1297 ms hiện tại; N=11 là 139 / 124 / 107 / 105 so với 101 ms. Đáp số trùng. Phí bước chuyển hoán vị (chạy dưới mặt nạ) ăn hết phần lợi, nên giữ chương trình cũ. Trung vị 7 lần xen kẽ, tải máy khoảng 50%, đã tắt hạ tốc của Windows (mục dưới).

## Windows hạ tốc tiến trình chạy nền (15/12/2026)

- Gọi lặp fannkuch-12 trong một tiến trình (i5-13600K, Windows 11 26300, kế hoạch điện High performance, tiến trình không có cửa sổ): hai lần đầu 1,09–1,19 s, từ khoảng giây thứ 3 là 4,1–6,6 s. Mức ưu tiên và affinity không đổi; chạy mỗi lần một tiến trình thì luôn 1,09–1,17 s.
- Tắt `ProcessPowerThrottling` (EcoQoS) bằng `SetProcessInformation` thì giữ 1,10–1,40 s.
- **SynBit nay tự làm việc này** (`synbit/power.py`, người dùng đồng ý ngày 15/12/2026): chỉ trong lúc có lượt chạy CPU từ Python, chỉ khi ứng dụng chủ chưa tự đặt chính sách, xong trả lại trạng thái cũ; `SYNBIT_CPU_FULL_SPEED=0` để tắt. Có thể tốn điện hơn. Chưa làm cho `synbit-server` và lời gọi thẳng lõi Rust.
- Đo lại (kernel nhỏ 4 triệu luồng × 400 lượt, lặp 20 giây trong tiến trình nền, lấy trung vị các lượt sau giây thứ 5, tải máy khoảng 54%, xen kẽ tắt/bật ba cặp): tắt 70 / 56 / 62 ms, bật 41 / 42 / 52 ms. Mức chậm phụ thuộc tải máy và kernel: lần này khoảng 1,4 lần, lần đo fannkuch ở trên khoảng 4 lần.
- Chưa đo với tiến trình có cửa sổ, dịch vụ Windows hay Windows Server.
- Khi đo tiến trình chạy lâu trên Windows phải tính đến việc này; các số đo mỗi lần một tiến trình ngắn ở trên không bị ảnh hưởng.

## ISPC trên ARM 64 bit và tự tải trình biên dịch (15/12/2026)

- **Đích dịch.** x86-64: `avx2-i32x8`, `--cpu=haswell`; aarch64 Linux: `neon-i32x4`, `--cpu=cortex-a53` (`synbit/ispc_translate.py`, `TARGETS`). Cờ chung giữ nguyên (`--opt=disable-fma`).
- **Tự tải.** ISPC 1.32.0 bản chính thức, so SHA-256 ghi trong `synbit/ispc_setup.py`. Đã tải thật và chạy được trên Windows, Linux x86-64 và Linux aarch64 (giả lập). Chương trình `ispc` đứng một mình: chép riêng `ispc.exe` sang thư mục trống vẫn dịch được kernel; trên Linux `ldd` chỉ thấy thư viện hệ thống. Thư viện `libispc` cùng cỡ (khoảng 220–310 MB) không cần nên không giải nén.
- **ARM mới kiểm bằng giả lập** (Docker Desktop, QEMU, Debian 12 arm64, lõi Rust biên dịch chéo): `tests.test_ispc_cpu`, `test_ispc_setup`, `test_power` chạy 31 bài, 28 đạt, 3 bỏ qua (chỉ dành cho Windows), gồm cả so từng bit chương trình ngẫu nhiên và NaN. Linux x86-64 trong Docker cùng bộ: đạt. Số đo tốc độ trong giả lập không có ý nghĩa, **tốc độ trên ARM thật chưa đo**. Cách đo đã gắn vào CI: `bench/arm_cpu.py` (ba bài Benchmarks Game, tắt/bật ISPC, so đầu ra từng byte).
- `bench/arm_cpu.py` chạy thử trên máy Windows i5-13600K 20 luồng (trung vị 3 lượt, riêng phần tính, máy đang có việc khác): mandelbrot-4000 707 → 65 ms, spectral-norm-2000 682 → 93 ms, fannkuch-11 2874 → 166 ms.

## Việc nhỏ bị cắt quá vụn (17/12/2026)

- **Lỗi.** `_each` cho luồng đầu chạy các mẩu `n // (số lõi × 16)` luồng; với 10.000 luồng và 20 lõi là mẩu 32 luồng, hơn 300 lời gọi Python/ctypes mỗi lần. Phí chia (~0,8 ms) lớn gấp hàng chục lần phần tính.
- **Sửa** (`synbit/ispc_cpu.py`): khi lần chạy còn rẻ (< 0,2 ms) mẩu sau to gấp đôi, trần `max(1024, n // (số lõi × 4))`; địa chỉ mảng chỉ lấy một lần. Kết quả giống từng bit.
- **Số đo** (i5-13600K, Windows 11, `rust_core.run(backend="cpu")`, `a[i]*3+1`, trung vị 21 lượt, card đang bị dùng 28%): 10k luồng 0,862 → 0,050 ms; 100k 0,852 → 0,120; 1M 1,65 → 1,10; 10M không đổi (11,5 → 12,3, nhiễu). Vòng lặp nặng và không đều (2.000–100.000 luồng, xen kẽ cũ/mới 30 lượt) đều nhanh hơn, 1,3–4 lần.
- NumPy vẫn nhanh hơn ở việc này (10k: 0,007 ms) vì phí cố định mỗi lời gọi còn ~0,05 ms. `backend="auto"` chạy phía CPU trong lõi Rust (bộ thông dịch), không qua ISPC.
