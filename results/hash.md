# Băm và mã hóa trên card: SHA-256, ChaCha20, AES-CTR, Speck32 (2026-12-13)

## Trả lời ngắn

- `synbit/hashing.py` có 4 thuật toán, viết bằng chính ngôn ngữ kernel của Synbit nên 4 nơi
  chạy (`ref` Python tham chiếu, `cpu` Rust, `gpu` CUDA, `vulkan`) cho đúng từng byte:
  - SHA-256: `sha256_many` (byte vào, mã ra), `sha256_device` (dữ liệu nằm sẵn trên card), và
    `sha256_u32_device` (1 từ `u32` đầu của mã băm cho mỗi phần tử).
  - ChaCha20 (RFC 8439): `chacha20_xor` và `chacha20_device`.
  - AES-CTR khóa 128/192/256 bit (FIPS 197): `aes_ctr_xor` và `aes_ctr_device`.
  - **Mới:** Speck32/64 (`speck32_device`): đổi mỗi khóa 32 bit thành một khóa khác theo chìa
    riêng, một đổi một, đổi ngược được. Dùng để **che khóa trước `group_by`/`join`/`argsort`**.
- **Đợt tối ưu theo phương pháp (mục bên dưới):** đo trước/sau trong cùng điều kiện trên CUDA,
  dữ liệu nằm trên card, dùng lại `out`:
  - SHA-256 1M × 32 byte: **3,32 → 0,25–0,28 ms** (nhanh ~12×).
  - SHA-256 64K × 1 KiB: **3,95 → 0,61–0,68 ms** (~6×).
  - ChaCha20 64 MiB: **0,79–0,80 → 0,45–0,48 ms** (~1,7×).
  - AES-256-CTR 64 MiB: **1,1–1,2 ms**, không đổi (đã thử hai cách, không cách nào nhanh hơn).
- **Lỗi về độ đúng đã tìm ra và sửa:** lấy 32 bit đầu của SHA-256 làm khóa gom nhóm thì với
  2^20 khóa khác nhau có **146 cặp khóa bị gộp nhầm** (đúng như lý thuyết "nghịch lý ngày sinh",
  khoảng n²/2^33 ≈ 128). Speck32 là phép đổi một đổi một nên không bao giờ gộp nhầm. Bài đo và
  bài kiểm tra chuỗi xử lý đã chuyển sang Speck32.
- **Mạnh hơn CPU chưa?** Khi dữ liệu **đã nằm trên card** và kết quả ở lại đó: có, rất mạnh
  (ChaCha20 64 MiB ~0,5–1,2 ms so với OpenSSL 20 luồng 62–73 ms). Khi phải chép byte từ máy lên card
  rồi chép về: **không**, ngang hoặc chậm hơn thư viện C của CPU, vì thời gian chép chiếm gần hết.
- Quy tắc dùng: dữ liệu nhỏ (dưới ~1 MiB hoặc vài nghìn thông điệp) hoặc chỉ băm/mã hóa một lần
  rồi gửi đi: dùng CPU (`hashlib`, `cryptography`). Dữ liệu lớn **đã ở trên card**: dùng các hàm
  `*_device`, truyền `out=` nếu gọi lặp lại. Mã hóa trên card: ưu tiên ChaCha20 (nhanh hơn AES
  ~2,4×).

## Đợt 2: tối ưu theo phương pháp (2026-12-13)

Cách làm: trước khi sửa, đo **trần tốc độ bộ nhớ** của card (giống mô hình "roofline": so tốc độ
đạt được với tốc độ tối đa mà phần cứng cho phép) để biết thuật toán đang bị chặn bởi tính toán
hay bởi cách đọc/ghi bộ nhớ, rồi mới chọn cách sửa. Mỗi thay đổi được đo A/B bằng cùng một kịch
bản (trung vị 21–31 lần, cùng máy, cùng tiến trình khi có thể) và kiểm từng byte trước khi giữ lại.

| Đo trên RTX 4070, 64 MiB (16,8 triệu từ `u32`) | CUDA | Vulkan |
|---|---|---|
| Chép liền (luồng kề nhau đọc/ghi từ kề nhau) | 0,49–0,69 ms, 230–300 GB/s | 0,68–1,20 ms, 200–226 GB/s |
| Chép rải (mỗi luồng 64 byte, kiểu ChaCha20 cũ) | 0,91–1,28 ms, 115–177 GB/s | 0,85–1,34 ms, 150–180 GB/s |
| ChaCha20 cũ (1 luồng/khối) | 0,79–0,81 ms | 0,93–1,00 ms |
| ChaCha20 mới (2 luồng/khối) | **0,45–0,53 ms** | **0,63 ms** |
| AES-256-CTR (1 luồng/khối 16 byte) | 1,1–1,2 ms | 1,2–1,5 ms |

1. **SHA-256: bỏ "giấy nháp" trong bộ nhớ chung.** Ngôn ngữ kernel chưa có mảng riêng cho từng
   luồng, nên bản cũ ghi 16 từ lịch thông điệp ra bộ nhớ chung (64 MiB ở 1M thông điệp) và đọc
   hằng `K` từ bộ nhớ. Bản mới để Python viết thẳng 64 vòng ra thành câu lệnh, lịch thông điệp
   nằm trong 16 biến `w0..w15` (thanh ghi trên card), hằng là số viết sẵn. Không còn đọc/ghi
   bộ nhớ ngoài thông điệp và kết quả: **3,32 → 0,25–0,28 ms** (1M × 32 byte), **3,95 → 0,61–0,68 ms**
   (64K × 1 KiB). Đổi lại, dịch kernel SHA-256 lần đầu mỗi tiến trình mất **~0,5–0,57 s**
   (trước ~90 ms); ChaCha20 15–19 ms, AES 8–13 ms, Speck32 <1 ms.
2. **ChaCha20: sửa cách ghi bộ nhớ.** Đo cho thấy ChaCha20 cũ chạy **đúng bằng tốc độ phép chép
   rải**, tức là bị chặn bởi cách ghi, không phải bởi tính toán: mỗi luồng ghi 16 từ của khối
   mình, nên ở mỗi lệnh ghi, các luồng kề nhau ghi cách nhau 64 byte. Bản mới cho **2 luồng cùng
   tính một khối**, mỗi luồng ghi xen kẽ một nửa số từ, nên các lệnh ghi liền nhau hơn:
   0,80 → **0,45–0,48 ms** (đúng từng byte so với OpenSSL). Đã thử 4 luồng/khối: 0,57 ms (phần tính
   lặp lại bắt đầu tốn hơn phần bộ nhớ tiết kiệm được). Hằng `CHACHA_SHARE = 2` trong mã.
3. **AES: kết quả âm.** AES bị chặn bởi việc tra bảng, không phải bởi bộ nhớ: 2 luồng/khối mất
   1,9 ms, 4 luồng/khối mất 3,8 ms (so với 1,1 ms). Dùng 1 bảng T xoay 8/16/24 bit thay cho 4 bảng
   (bảng nhỏ hơn 4 lần): 1,02–1,15 ms so với 1,05–1,18 ms, nằm trong độ dao động, nên **giữ nguyên
   4 bảng**. Bước tiếp cho AES cần bộ nhớ chia sẻ trong nhóm luồng (shared memory) để đặt bảng,
   hoặc AES "bitsliced"; ngôn ngữ kernel hiện chưa có shared memory.
4. **Chọn đúng công cụ cho khóa gom nhóm (Speck32).** `group_by`/`join` trên card vốn đã tự băm khóa
   bên trong, nên băm trước chỉ có ích khi cần **che** khóa gốc. Băm rồi cắt còn 32 bit thì gộp
   nhầm khóa (146 cặp trong 2^20 khóa, đã tái hiện bằng `hashlib`). Speck32/64 là mã khối 32 bit:
   một đổi một (không gộp nhầm), chủ chìa đổi ngược được (`inverse=True`), và rẻ hơn SHA-256 rất
   nhiều (22 vòng cộng/xoay/xor trên nửa 16 bit). 4,2 triệu khóa: **0,45–0,94 ms** trên CUDA.
   Giới hạn: khối 32 bit nhỏ, ai thấy đủ nhiều cặp (gốc, đã đổi) có thể dựng bảng tra, nên chỉ
   dùng để che mã định danh trong chuỗi xử lý, không dùng để bảo vệ bí mật.

## Thay đổi ở đợt 1 (giữ để đối chiếu)

- Bản đầu đi qua `agent.Session`: mỗi lần gọi băm tên mảng, chép các mảng đệm toàn số 0, dịch
  lại kernel (~90 ms) → 1 triệu SHA-256 mất 1-1,5 s. Bản sau đi thẳng qua lớp chạy của
  `tables._Work`, dịch mỗi kernel **một lần** cho cả tiến trình (`_Run.compile` có bộ nhớ đệm theo
  mã nguồn), và kernel tự đệm thông điệp SHA-256 nên máy chỉ chép byte gốc.
- Giữ bảng hằng AES trên card giữa các lần gọi (`_CONSTANTS`), dùng chung buffer phụ cho các
  kernel `-> None` (`_DUMMY`), thêm `out=` cho mọi hàm `*_device`. (Vùng nhớ nháp SHA-256 và bảng
  `K` đã bỏ hẳn ở đợt 2.)
- AES dùng 4 bảng T (mỗi bảng 256 từ) + S-box; khóa mở rộng tính trên máy (rất nhỏ). Bộ đếm CTR
  128 bit big-endian, có nhớ giữa các từ và quay vòng ở 2^128 giống OpenSSL.

## Độ đúng

`tests/test_hashing.py` (23 bài, đạt, ~15 s, phần lớn là thời gian dịch SHA-256 cho từng nơi chạy)
đối chiếu `hashlib` và `cryptography` (OpenSSL) trên mọi nơi chạy có mặt: độ dài sát biên đệm
SHA-256 (0, 1, 54-57, 63-65, 119, 120, 128, 300), trộn thông điệp ngắn dài, mảng 2 chiều, vector
RFC 8439 và FIPS 197 C.1, AES đủ 3 cỡ khóa, bộ đếm CTR nhớ qua từ và quay vòng, ChaCha20 với độ dài
lẻ (1, 63, 65, 129, 700 byte: khối cuối chia cho 2 luồng). Speck32: vector công bố của tác giả
(khóa `1918 1110 0908 0100`, `6574 694c` → `a868 42f2`), bản Speck viết lại độc lập trong bài
kiểm tra trên 300 từ ngẫu nhiên, đổi ngược, 2^20 khóa qua `group_by` ra đúng 2^20 nhóm (trong khi
32 bit SHA-256 ra ít hơn), chuỗi Speck → `group_by` → ChaCha20 đổi ngược ra đúng tổng theo khóa gốc.
Bài đo cũng kiểm byte-từng-byte trước khi đo.

## Cách đo và số liệu

Lệnh: `python bench/hash_bench.py 15` (ghi `results/hash.json`). Seed 2026, trung vị 15 lần,
RTX 4070 (driver 610.88), i5-13600K (20 luồng logic), Python 3.14.5, cryptography 50.0.2
(OpenSSL, AES dùng lệnh AES-NI). Số A/B ở mục "Đợt 2" đo bằng kịch bản riêng (cùng hàm, trung vị
21–31 lần, chạy 2–3 lượt).

**Cảnh báo nhiễu:** lúc chạy bản đo cuối, máy đang bị các phiên khác dùng (CPU ~40% bận): vòng
`hashlib` 1M mất 1,6–1,9 s so với 0,46 s ở đợt 1, và số trên card dao động tới 2× giữa hai lần
chạy liền nhau. Bảng dưới là lần chạy cuối, chỉ tin bậc độ lớn; so sánh trước/sau dùng bảng A/B.

- "Cả lời gọi" = byte vào, byte ra (chép lên, chạy, chép về).
- "Nằm trên card" = dữ liệu đã `blocks.put` lên trước, kết quả ở lại card, có chờ card xong; gồm
  cấp phát buffer kết quả mỗi lời gọi (ở 64 MiB, riêng việc cấp phát đã tốn 3–8 ms).
- "Dùng lại `out`" = như trên, nhưng truyền `out=` đã cấp phát sẵn.

| Việc | CPU 1 luồng | CPU 20 luồng | Cả lời gọi CUDA / Vulkan | Nằm trên card CUDA / Vulkan | Dùng lại `out` CUDA / Vulkan |
|---|---|---|---|---|---|
| SHA-256, 1.048.576 × 32 byte | 1.888 ms (vòng hashlib, máy bận) | — | 178 / 306 ms | 7,5 / 5,7 ms | **0,48 / 4,0 ms** |
| SHA-256, 65.536 × 1 KiB | 203 ms (vòng hashlib) | — | 446 / 533 ms | 11,8 / 4,7 ms | **1,04 / 6,3 ms** |
| SHA-256, 1.024 × 32 byte | 1,6 ms | — | 3,6 / 13,0 ms | 1,7 / 4,6 ms | 1,4 / 4,8 ms |
| ChaCha20, 64 MiB | 233 ms | 62,7 ms | 165 / 251 ms | 6,0 / 14,8 ms | **1,15 / 2,6 ms** |
| ChaCha20, 1 MiB | 1,3 ms | 3,4 ms | 5,3 / 7,9 ms | 2,3 / 2,7 ms | **0,31** / 3,7 ms |
| AES-256-CTR, 64 MiB | 115 ms | 44,8 ms | 211 / 255 ms | 28,5 / 23,1 ms | **6,1 / 10,9 ms** |
| AES-256-CTR, 1 MiB | 1,4 ms | 2,9 ms | 8,1 / 20,4 ms | 3,4 / 4,8 ms | 1,25 / 5,2 ms |
| Speck32, 4.194.304 từ | 7.266 ms (NumPy cả mảng, máy bận) | — | — | 6,9 / 18,6 ms | **0,94 / 9,7 ms** |
| Chuỗi 1M: Speck32 → `group_by` → ChaCha20 | 1.714 ms (NumPy + OpenSSL) | — | — | **59,7 / 184 ms** | — |

Cột "CPU 20 luồng" của SHA-256 gọi hashlib từng thông điệp trong 20 luồng, bị khóa GIL nên không
nhanh hơn 1 luồng: bỏ, không dùng làm mốc. Mốc CPU của chuỗi xử lý nay viết bằng NumPy theo cả mảng
(công bằng hơn bản đợt 1 gọi hashlib từng phần tử, 5,2 s). Lần chạy trước đó (cùng mã trừ AES,
máy cũng bận) cho chuỗi 72 ms CUDA / 42 ms Vulkan: thứ tự CUDA/Vulkan đảo giữa hai lần, nên
chưa kết luận nơi nào nhanh hơn cho chuỗi này.

Đọc bảng:

- Card chỉ thắng rõ khi dữ liệu nằm sẵn trên card **và** dùng lại buffer kết quả: cấp phát 64 MiB
  mỗi lời gọi tốn nhiều hơn cả phần tính (ChaCha20: 6,0 ms có cấp phát, 1,15 ms không).
- Cả lời gọi (chép lên/về qua PCIe): vẫn chậm hơn CPU ở 64 MiB.
- Dữ liệu nhỏ (1 MiB, 1.024 thông điệp): CPU một luồng vẫn ngang hoặc thắng.
- Vulkan dao động mạnh hơn CUDA khi máy bận (phí cố định mỗi lần chạy ~0,1–0,6 ms, có lúc vài ms).

## Vấn đề gặp khi viết (để người sau khỏi mất công)

- Bẫy đo bản đầu: `Session.run` trả kết quả đệm khi lời gọi giống hệt → đo nhầm bộ nhớ đệm.
  Bản mới không qua Session nên không còn bẫy này.
- Ngôn ngữ kernel: số trần là `i32`, hàm phụ lấy kiểu theo đối số, nên viết `rotr(x, u32(7))`.
  Không có `~`: dùng `x ^ u32(4294967295)`. Hàm phụ trả một giá trị nên nửa vòng ChaCha20, các
  vòng AES và 64 vòng SHA-256 được Python sinh thẳng thành câu lệnh. Không đánh chỉ số biến
  theo giá trị lúc chạy được: ChaCha20 2 luồng/khối chọn từ cần ghi bằng `if part == 1`.
- Không có mảng riêng cho từng luồng: muốn giữ dữ liệu trong thanh ghi thì phải đặt tên từng biến
  (`w0..w15`), đổi lại kernel dài hơn và dịch lâu hơn (~0,5 s cho SHA-256, một lần mỗi tiến trình).
- Đo trên máy dùng chung: phải chạy A/B trong cùng kịch bản, nhiều lượt, và kiểm lại một kết quả
  "tốt" trước khi tin (ở đây AES 1 bảng lần đầu trông nhanh hơn 10%, đo lại thì không).

## Giới hạn

- Chưa có SHA-3, BLAKE, HMAC, GCM/Poly1305 (xác thực), khóa bất đối xứng.
- ChaCha20 và AES-CTR là mã thuần, không xác thực: cần thêm MAC nếu dữ liệu có thể bị sửa.
  AES tra bảng theo dữ liệu bí mật (rò rỉ qua bộ nhớ đệm trên CPU, không cam kết gì trên card):
  không thay thư viện mật mã đã kiểm định khi cần chống tấn công kênh phụ.
- Speck32 khối 32 bit: chỉ để che mã định danh, không để bảo vệ bí mật.
- Bộ đếm ChaCha20 32 bit (tối đa 256 GiB cho một khóa + nonce), vượt thì từ chối.
- Mọi lời gọi chạy trên card 0.

## Bước tiếp (nếu cần mở rộng)

1. Thêm bộ nhớ chia sẻ trong nhóm luồng (shared memory) hoặc trao đổi giữa các luồng (warp
   shuffle) vào ngôn ngữ kernel: ChaCha20 ghi liền hoàn toàn mà không phải tính lặp, AES đặt bảng
   vào shared memory. Đây là thay đổi ở trình biên dịch, cần đổi phiên bản ảnh mã lệnh.
2. Lưu chương trình đã dịch ra đĩa để lần gọi đầu của SHA-256 không mất ~0,5 s.
3. Bổ sung HMAC / Poly1305 / AES-GCM nếu cần mã hóa có xác thực trên card.
