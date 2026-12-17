# Nhân ma trận int8 / int4 (2026-12-16, cập nhật 2026-12-17)

Mã: `synbit/int8_matmul.py`, `rust/src/coop.rs`; đo: `bench/int8_matmul_bench.py`; kiểm thử: `tests/test_int8_matmul.py` (48 bài đạt, cùng 9 bài f16).

## 2026-12-17 (khuya): chọn cỡ ô Vulkan theo cỡ kết quả

Trước đây mỗi card chỉ có một ô (đo ở 1024³, RTX 4070 ra 4×4). Nay mỗi lớp cỡ kết quả (số khối 64 hàng × 64 cột, làm tròn lên lũy thừa 2, tối đa 4096) có ô riêng, đo một lần khi gặp lần đầu rồi ghi nhớ theo tên card. Kết quả vẫn giống từng giá trị (mọi ô cho cùng kết quả, có kiểm thử). Cách làm: [docs/INT8_MATMUL.md](../docs/INT8_MATMUL.md) mục "Tự chọn cỡ ô".

**K không đổi thứ hạng ô.** Đo 16 hình M ∈ {16, 128, 512, 2048} × N ∈ {512, 4096} × K ∈ {1024, 4096}: ô nhanh nhất ở K = 1024 và K = 4096 luôn trùng nhau. Vì vậy lớp chỉ theo M và N, và đo ở K = 1024 cho rẻ.

**Lợi so với ô 4×4 cũ** (RTX 4070, `--only tiles --runs 5`, ms nhân nhỏ nhất, đồng hồ card, card 2 %, CPU toàn máy 32 %; ô lớp chọn khi đo ở K = 1024 trùng ô nhanh nhất thật ở cả 8 hình):

| M × K × N | ô chọn | ms | ô 4×4 ms | nhanh hơn |
|---|---|---|---|---|
| 16 × 1024 × 512 | 1×1 | 0,013 | 0,031 | 2,41× |
| 16 × 4096 × 4096 | 2×4 | 0,100 | 0,147 | 1,47× |
| 512 × 4096 × 512 | 2×4 | 0,090 | 0,115 | 1,27× |
| 128 × 4096 × 4096 | 4×4 | 0,135 | 0,135 | 1,00× |
| 512 × 4096 × 4096 | 4×4 | 0,449 | 0,449 | 1,00× |
| 2048 × 4096 × 512 | 4×4 | 0,234 | 0,234 | 1,00× |
| 2048 × 4096 × 4096 | 4×4 | 1,688 | 1,688 | 1,00× |
| 4096³ | 4×4 | 3,268 | 3,268 | 1,00× |

**Giá của lần đo đầu** (một lần cho mỗi lớp trên mỗi card, sau đó đọc từ tệp): 64×4096 53 ms, 512×512 27 ms, 2048×4096 546 ms, 4096×4096 898 ms; lần gọi sau 3,3 / 1,3 / 16,3 / 33,1 ms trọn gói. Muốn tránh thì gọi trước `tune_coop(m=..., n=...)`.

**Chưa làm / giới hạn.** Đường 2:4 dùng chung bảng ô của đường dày (ở 16×4096² và 2048³ thứ hạng giống nhau, chưa đo hết các lớp). Chỉ đo trên một card. Lần chạy `--only sparse` sau khi đổi bị nhiễu (card 22 % do phiên khác, card hạ xung sau phần NumPy: 16×4096² 0,44 / 0,31 ms), không dùng làm số.

Chạy lại: `PYTHONPATH=. python bench/int8_matmul_bench.py --only tiles --runs 5` (đổi hình bằng `--tile-shapes`). Kiểm thử: `tests/test_int8_matmul.py` (48 bài đạt).

## 2026-12-17 (tối): trọng số 2:4 trên Vulkan

Vulkan không có lệnh nhân thưa (các phần mở rộng ma trận hợp tác chỉ có nhân dày: [VK_KHR_cooperative_matrix](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html), [VK_NV_cooperative_matrix2](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_cooperative_matrix2.html), [VK_EXT_cooperative_matrix_maintenance1](https://www.phoronix.com/news/Vulkan-1.4.359)). Cách làm: giữ B nén trên card (5/8 số byte), một nhân thứ hai bung mỗi bước K vào vùng nhớ dùng chung rồi nhân dày. Bố cục và bẫy: [docs/INT8_MATMUL.md](../docs/INT8_MATMUL.md) mục 3.

**Đúng sai.** Khớp NumPy từng giá trị: mọi cách đặt 0/1/2 số khác 0 trong mỗi nhóm với giá trị cực trị, nhóm cuối thiếu (K = 131), mọi cỡ ô {1,2,4}², M ∈ {1, 37, 130}; tràn int32 với K = 140000; các cỡ (1,32,16), (5,7,3), (33,100,70), (128,4096,520). Lõi từ chối B không theo mẫu 2:4 và báo cột, hàng. Kiểm thử: 47 bài int8/int4 + 9 bài f16 đạt; cả bộ kiểm thử 766 bài đạt (15 bỏ qua).

**Cách đo.** `PYTHONPATH=. python -X utf8 bench/int8_matmul_bench.py --only sparse --runs 5 --shapes 16x4096x4096,256x4096x4096,2048x2048x2048,4096x4096x4096`. RTX 4070, driver 610.88, Vulkan 1.4.341, subgroup 32, ô 4×4, hạt giống 2026. Cùng một B đã `prune_2_4`, giữ dày và giữ nén; thời gian nhân theo đồng hồ card, nhỏ nhất / trung vị của các vòng xen kẽ. Bảng dưới đo lúc card gần rảnh bằng kịch bản tạm cùng cách (15 lần); 4096³ đo lại hai lần khi card rảnh.

| M × K × N | dày (ms) | 2:4 (ms) | 2:4 / dày | TOPS dày / 2:4 (hiệu dụng) |
|---|---|---|---|---|
| 16 × 4096² | 0,137 | 0,117 | 0,85 | 4 / 5 |
| 256 × 4096² | 0,262 | 0,208 | 0,79 | 33 / 41 |
| 2048³ | 0,504 | 0,388 | 0,77 | 34 / 44 |
| 4096³ | 3,325–3,366 | 2,556–2,584 | 0,77 | 41 / 54 |

Lần chạy bằng `--only sparse` khi một phiên khác dùng card 31–45%: 256 × 4096² 0,232 / 0,183 (0,79); 4096³ 3,280 / 2,552 (0,78); hàng 16 × 4096² và 2048³ lệch nhiều (0,637 / 0,552 và 0,686 / 0,347), vì card hạ xung nhịp sau khi CPU tính bản NumPy để so. Lần đầu 4096³ khi card bận ~45%: 6,43 / 5,22.

**Theo cỡ ô** (dày / 2:4, ms nhỏ nhất của 10 lần): 2:4 nhanh hơn ở mọi ô.

| M × K × N | 4×4 | 2×4 | 4×2 | 2×2 | 1×4 |
|---|---|---|---|---|---|
| 16 × 4096² | 0,136 / 0,117 | **0,101 / 0,075** | 0,129 / 0,122 | 0,130 / 0,108 | 0,133 / 0,096 |
| 2048³ | **0,506 / 0,389** | 0,655 / 0,430 | 0,818 / 0,701 | 0,936 / 0,719 | 0,938 / 0,639 |

Ô tốt nhất đổi theo cỡ (M nhỏ hợp 2×4). Từ tối 17/12 ô được chọn theo lớp cỡ kết quả (mục ngay trên).

**Chưa rõ.** Chưa tách được tốc độ đến từ việc đọc ít byte hơn (B bớt 37,5%) hay từ việc đi qua vùng nhớ chung. Nếu là vì vùng nhớ chung thì B dày đi qua vùng nhớ chung có thể cũng nhanh hơn (chưa thử). Chỉ đo trên một card.

## 2026-12-17 (chiều): nạp trước, ô 128×128, lượng tử lại trên card, kiểm Freivalds, trọng số thưa 2:4

Giải thích và cách dùng: [docs/INT8_MATMUL.md](../docs/INT8_MATMUL.md) (mục "Bốn kỹ thuật"). Kiểm thử: 45 bài int8/int4 + 9 bài f16, đạt.

**Cách đo.** `PYTHONPATH=. python -X utf8 bench/int8_matmul_bench.py --only tech --runs 7` (hàng M=16 và M=256 đo lại với `--runs 9` sau khi cho đối tượng Requant nhớ bảng). RTX 4070 (sm_89, 46 SM), driver 610.88, NVRTC 12.9, Windows 11, hạt giống 2026; B của bản 2:4 là `prune_2_4(B)`. "Chỉ nhân": A, B đã trên card, chạy liền 20 lần rồi mới đợi card, chia 20; lấy **nhỏ nhất** (trong ngoặc: trung vị) của 21 vòng xen kẽ 4 cách chạy. Card dùng chung với phiên khác nên nhiễu chỉ làm chậm thêm; chênh lệch dưới ~20% không nên tin. "Giữ B": `Weights.matmul` trọn gói (gửi A lên, nhân, chép kết quả về), trung vị (nhỏ nhất–lớn nhất) của 7–9 vòng xen kẽ. Mọi hàng ≤ 2048³ khớp NumPy từng giá trị (4096³ không so vì NumPy quá chậm; cùng nhân đã được so ở kiểm thử và ở các cỡ khác).

**Chỉ nhân (ms) và nghìn tỉ phép/giây (TOPS):**

| M × K × N | nhân được chọn (dày / 2:4) | dày | dày + lượng tử lại | 2:4 | 2:4 + lượng tử lại | TOPS dày / 2:4 |
|---|---|---:|---:|---:|---:|---:|
| 16×4096×4096 | i8mm64 / s8mm | 0,036 | 0,037 | 0,031 | 0,031 | 15 / 17 |
| 256×4096×4096 | i8mm64 / s8mm | 0,095 | 0,095 | 0,071 | 0,078 | 90 / 121 |
| 1024³ | i8mm64 / s8mm | 0,035 | 0,036 | 0,031 | 0,036 | 61 / 69 |
| 2048³ | i8mm / s8mm | 0,153 | 0,151 | 0,118 | 0,141 | 112 / 145 |
| 4096³ | i8mm / s8mm | 1,012 | 1,029 | 0,890 | 0,956 | 136 / 154 |

- So với bản sáng cùng ngày (ô 64×64, không nạp trước): 4096³ 1,39–1,455 → **1,01 ms** (94–99 → 136 TOPS, ~58% của 233); 2048³ 0,179–0,21 → 0,153. int4 4096³ chỉ nhân (bảng `--only cuda`, chạy liền): 0,572 ms ≈ 240 TOPS.
- Lượng tử lại trong nhân gần như không tốn thêm thời gian nhân (cùng số trong nhiễu).
- 2:4 nhanh hơn dày 12–25% ở cỡ lớn (đọc 62,5% số byte trọng số), ngang ở 1024³ (quá ít ô).
- M nhỏ (16 hàng) bị giới hạn bởi tốc độ đọc bộ nhớ (~500 GB/s), không phải bởi tensor core: 15 TOPS là bình thường.

**Trọn gói với B giữ trên card (ms):**

| M × K × N | int32 | lượng tử lại (int8 về) | + kiểm Freivalds | 2:4 | 2:4 + lượng tử lại + kiểm |
|---|---:|---:|---:|---:|---:|
| 16×4096×4096 | 0,278 | 0,261 | 0,393 | 0,271 | 0,381 |
| 256×4096×4096 | 0,725 | 0,497 | 0,763 | 0,646 | 0,636 |
| 1024³ | 0,641 | 0,579 | 0,678 | 0,560 | 0,581 |
| 2048³ | 4,40 | 2,81 | 4,15 | 3,97 | 2,91 |
| 4096³ | 8,53 | **4,51** | 7,36 | 8,09 | 4,88 |

- Lượng tử lại: chép về 1/4 số byte nên 4096³ nhanh gần **gấp đôi** (8,5 → 4,5 ms); 2048³ 4,4 → 2,8.
- Kiểm Freivalds tốn thêm ~0,1 ms ở cỡ nhỏ (hai nhân nhỏ trên card + chép 4M số 64 bit về), ở cỡ lớn chìm trong nhiễu; bật cả lượng tử lại, 2:4 và kiểm vẫn nhanh hơn int32 không kiểm ở 2048³ và 4096³ (`--runs 7`, "+ kiểm" ở hàng 4096³ nhỏ hơn int32 là do nhiễu).
- **Kết quả âm đã sửa:** ở M=16, bản đầu lượng tử lại trọn gói 0,38 ms so với int32 0,30: mỗi lần gọi dựng lại bảng tham số (~0,03 ms) và gửi 48 KB lên. Cho card nhớ bảng đã gửi và cho Requant nhớ bảng đã dựng (tham số là mảng chỉ đọc, gán lại thì dựng lại) → 0,26 ms.

**Bài học, đo bằng cách hỏi driver số thanh ghi / byte bộ nhớ cục bộ / vùng nhớ chung của từng nhân:**
- Mảng cộng dồn `c[MI][NJ][4]` không được trải vòng lặp (`#pragma unroll`) thì bị đẩy ra bộ nhớ cục bộ: chậm ~1,5 lần. Sau khi sửa: i8mm 120 thanh ghi / 0 byte cục bộ / 40 KB chung; i8mm64 120 / 0 / 30 KB; s8mm 239 / 0 / 38,9 KB.
- `cp.async.cg` (bỏ qua L1) chậm hơn `.ca` ~40% ở 4096³.
- Không lợi, đã bỏ: 3 và 4 tầng nạp trước; ô 64×64 có cp.async; `ldmatrix`; bản thưa 256 luồng (hơi chậm hơn).
- Chọn ô: 128×128 khi số ô ≥ số khối card chạy cùng lúc (hỏi driver), không thì 64×128. Ở 16×4096² ô 128×128 mất 0,052 ms so với 0,032 của 64×128; ở 2048³ thì ngược lại (0,149 so 0,161).
- Đo "chỉ nhân" từng lần một có đợi card thì mỗi lần thêm ~0,2 ms (Windows), lấn át nhân nhỏ: 16×4096² ra 0,27 ms thay vì 0,036. Vì vậy chạy liền 20 lần rồi chia.

## 2026-12-17: int4, giữ B trên card, dùng lại vùng nhớ, tự chọn cỡ ô, cách đo mới

**Cách đo mới** (`PYTHONPATH=. python bench/int8_matmul_bench.py --runs 9 --peak-tops 233`):
- In tải card (nvidia-smi) và tải CPU toàn máy ngay trước khi đo; đo tốc độ chép RAM↔card ngay trên máy.
- Trọn gói: các cách chạy xen kẽ theo vòng, một lần nóng máy, trung vị kèm nhỏ nhất–lớn nhất.
- "Chỉ nhân" và tách bước Vulkan: các lần liền nhau. **Bẫy:** xen giữa NumPy (hàng trăm ms chỉ CPU) làm card nghỉ, hạ xung nhịp (thấy 210–495 MHz, P5), lần nhân sau chậm 5–15 lần: 2048² chỉ nhân ra 3,0 ms trong vòng xen kẽ nhưng 0,21 ms khi chạy liền.
- "Trần chép" = byte phải qua đường nối (A, B lên; C về) / tốc độ đo được. Trọn gói không thể nhanh hơn nếu dữ liệu ở RAM.
- `--peak-tops` do người chạy đưa vào, không ghi cứng. 233 là int8 dày (không thưa) của RTX 4070 theo các trang thông số bên thứ ba (hmc-tech.com, flopper.io, gpupoet.com); trang NVIDIA ghi "466 AI TOPS" là số có thưa 2:4. Chưa đối chiếu được sách trắng Ada.

**Máy dùng chung, rất nhiễu:** trong các lần đo này CPU toàn máy 13–91% và card 3–30% do phiên khác; chênh lệch nhỏ hơn ~2 lần không nên tin. RTX 4070, driver 610.88, Windows 11, hạt giống 2026.

**Chỉ nhân CUDA, chạy liền 20 lần, cùng phiên (số sạch nhất):**

| Cạnh | int8 ms (nhỏ nhất) | int8 nghìn tỉ phép/giây | % của 233 |
|---:|---:|---:|---:|
| 1024 | 0,044 | 49 | 21% |
| 2048 | 0,210 | 82 | 35% |
| 3072 | 0,659 | 88 | 38% |
| 4096 | 1,455 | 94 | 40% |

int4 chỉ nhân: 4096² 0,74–0,85 ms ≈ 160–170 nghìn tỉ phép/giây (gần gấp đôi int8, đúng như phần cứng hứa); 2048² 0,13 ms ≈ 131.

**Trọn gói CUDA 4096² (bản đo ít nhiễu nhất, trung vị 9 vòng):** int8 10,3 ms, giữ B trên card 6,7 ms, int4 8,7 ms, int4 giữ B 6,4 ms; trần chép int8 7,3 ms; NumPy f32 441 ms. Tức là trọn gói đã gần trần chép (~70%) và nhanh hơn BLAS f32 ~40 lần. Trước khi bỏ chép thừa: 42–44 ms. Lần đo khác lúc CPU 91%: 26,8 ms (nhỏ nhất 8,3).

**Nguyên nhân lớn nhất còn lại đã sửa:** kết quả CUDA được `.copy()` thêm sau khi tải về. Mảng tải về vốn đã thuộc người gọi (vùng nhớ ghim, trả kho khi bỏ). Chép 64 MB vào bộ nhớ mới mất ~15 ms vì hệ điều hành cấp từng trang lần đầu (`np.empty(16M).fill(0)` đo riêng 15–16 ms). Đo riêng ở 4096²: gửi A 16 MB 2,8 ms, chép C 64 MB về 5,1 ms, chép + `.copy()` 20,2 ms; `Weights.matmul` 22,4 → 15,0 ms.

**Vulkan, ô 4×4 (card đang bị phiên khác dùng ~30%):** trọn gói 1024² 4,1 ms, 4096² 56 ms (nhỏ nhất 42); giữ B 47 ms; NumPy f32 463 ms. Tách bước 4096² (liền nhau): chuẩn bị 6,6 | gửi lên 5,3 | nhân 18 | chép về 11,1 | đọc ra 14,8 ms. Nhân 18 ms ở đây so với 3,3–3,8 ms khi card rảnh, nên là nhiễu. "Đọc ra" 15 ms là chép vào mảng NumPy mới, cùng lý do cấp trang như trên; muốn bỏ cần cho người gọi đưa sẵn mảng kết quả (chưa làm).

**Tự chọn cỡ ô Vulkan** (1024³, đồng hồ card, nhỏ nhất, xen kẽ theo vòng): lúc card rảnh 4×4 0,073 | 2×4 0,088 | 4×2 0,106 | 2×2 0,127 | 1×4 0,138 | 1×2 0,167 | 4×1 0,201 | 2×1 0,206 | 1×1 0,237 ms (29 đến 9 nghìn tỉ phép/giây). Lúc card bận thứ tự giữ nguyên, số chậm 3–7 lần. **Bẫy:** đo lần lượt từng ô (không xen kẽ) lúc card đang ở xung nhịp thấp thì ô đo sau được lợi: lần đầu ra 1×1 2,77 ms và giảm đều ~0,24 ms mỗi ô theo thứ tự đo. Mọi ô cho cùng từng giá trị (có kiểm thử).

**Chưa làm được, cần người dùng:** đo trên card AMD/Intel/máy khác; nhờ người ngoài viết bài đo; một lần đo lúc máy hoàn toàn rảnh. Giải thích: [docs/INT8_MATMUL.md](../docs/INT8_MATMUL.md).

**Phương pháp.** RTX 4070 12 GB (sm_89), driver 610.88, Windows 11, Python 3.14, NumPy 2.5; hạt giống 2026; trung vị 15 lần. Máy dùng chung: card đang chạy ~40% do phiên khác nên số có dao động (một lần đo 2048² chỉ nhân ra 1,7 ms thay vì 0,3 là do nhiễu này); chỉ nên tin chênh lệch lớn. Mọi cỡ ≤ 2048 so từng giá trị với NumPy: khớp. Lệnh: `PYTHONPATH=. python bench/int8_matmul_bench.py`.

## Đường tensor core (nhân dùng vùng nhớ dùng chung, ô 64×64)

| Cạnh | Trọn gói (ms) | Chỉ nhân (ms) | NumPy int32 (ms) | NumPy f32 BLAS (ms) |
|---:|---:|---:|---:|---:|
| 256 | 0,56 | 0,019 | 8,2 | 0,22 |
| 512 | 2,33 | 0,077 | 82,1 | 0,81 |
| 1024 | 3,51 | 0,145 | 1883,6 | 18,9 |
| 2048 | 14,17 | 0,303 | 33682 | 94,7 |
| 4096 | 42,67 | 1,529 | không đo | 484 |

- "Trọn gói" gồm tải lên dữ liệu thô, đệm/chuyển vị B trên card, nhân, tải về. "Chỉ nhân" là dữ liệu đã nằm trên card.
- 4096² chỉ nhân ≈ 90–100 nghìn tỉ phép/giây, nhanh hơn ~4,8 lần bản đầu (không chia ô, 6,59 ms ≈ 20,8 nghìn tỉ phép/giây).
- **Nguyên nhân 700 ms ở bản đầu (đã giải thích):** chuyển vị B int8 bằng NumPy ở 4096² mất ~110–124 ms, cắt kết quả ~11 ms, đệm ~6 ms (đo bằng kịch bản tạm, không lưu trong kho). Một phần số 700 ms có lẽ là nhiễu từ phiên khác. Sau khi chuyển đệm/chuyển vị lên card và cắt trong nhân: 4096² trọn gói 42–46 ms.
- Đúng ở cỡ lớn: 4096×4096×4096 và 3001×777×5003 so 48 hàng ngẫu nhiên + hàng cuối với NumPy int32: khớp.
- So với đường SynBit cũ (`synbit.ndarray`, mảng i32, trọn gói, một lượt, bản nhân đầu): 1024² 70,6 so 8,4 ms; 2048² 775,6 so 28,4 ms.
- NumPy int32 `@` không dùng BLAS nên rất chậm; so với float32 BLAS thì tensor core thắng từ cạnh 512 khi chỉ nhân và từ 1024 khi trọn gói.

## Đường chạy khắp nơi (chương trình `dot4`)

Một lượt đo, trọn gói (`backend=`), kết quả khớp từng giá trị với NumPy (≤ 512 so hết; 1024 so 8 hàng):

| Cạnh | CPU (ms) | Vulkan (ms) | CUDA không tensor (ms) |
|---:|---:|---:|---:|
| 128 | 2,0 | 0,7 | 0,6 |
| 512 | 7,5 | 3,4 | 2,9 |
| 1024 | 38,4 | 24,8 | 15,3 |

Cả ba nhanh hơn NumPy int32 (~1,6–1,9 s ở 1024²) hàng chục đến trăm lần, nhưng chậm hơn tensor core (3,5 ms ở 1024²).

## Vulkan cooperative matrix (đã vào lõi)

Mã lõi: `rust/src/coop.rs` (tự lắp SPIR-V, thiết bị Vulkan riêng, không phải một backend chạy chương trình). Gọi từ Python: `matmul_int8(a, b, backend="coop")`, hỏi card: `coop_ready()`. Bản thử gốc và dò kiểu hỗ trợ: `experiments/coop_matrix/` (`int8_coop.py`, `probe.py`; gói `vulkan` cài riêng).

- RTX 4070 (driver 610.88, Vulkan 1.4.341) có `VK_KHR_cooperative_matrix`, kiểu s8×s8→s32 cỡ 16×16×32 và 16×8×32. Lõi tự kiểm tính năng, kích thước nhóm luồng (subgroup) và kiểu hỗ trợ; thiếu một thứ thì báo lý do và đường tự động bỏ qua.
- **Khớp NumPy int32 từng giá trị** ở các cạnh lẻ (1×1×1, 5×3×7, 70×33×65, 257×129×300), giá trị cực trị, rỗng, và tràn int32 (K = 140000 toàn −128). Các phép thử trong `tests/test_int8_matmul.py` (tự bỏ qua khi máy không có card hay lõi chưa dựng lại).
- **Chia ô quyết định tốc độ** (chỉ nhân, card dùng chung nên nhiễu; `int8_coop.py [TMxTN] cạnh...`): mỗi nhóm luồng tính một khối (16·tm)×(16·tn). 1×1: 9–10 nghìn tỉ phép/giây; 2×2: 13–20; 4×2: 20–26; **4×4: 30–41 (4096² = 3,3–3,8 ms)**; 8×4: 4,7 (tràn thanh ghi); 4×8: 14–30. Chọn 4×4. CUDA tensor đã chia ô: 90–100 (4096² 1,5 ms). Các số 2–8 nghìn tỉ ban đầu của bản không chia ô vừa chậm vừa bị card dùng chung làm nhiễu.
- **Trọn gói** (đẩy A, B lên, nhân, lấy C về, đệm bằng 0 trên máy, ms trung vị 9 lần; `bench/int8_matmul_bench.py 9 --coop`): 256² 1,4 | 512² 2,8 | 1024² 9,6 | 2048² 28,9 | 4096² 78,7. NumPy float32 (BLAS) cùng máy: 0,2 | 0,9 | 30 | 90 | 494. Nghĩa là từ ~1024 trở lên Vulkan nhanh hơn BLAS, nhỏ hơn thì chi phí cố định (cấp phát, sao chép) lấn át.
- **Bẫy đã gặp:** vùng nhớ máy dùng để đọc kết quả về phải có cờ `HOST_CACHED`; không có thì 4096² mất 351 ms (đọc bộ nhớ ghi-gộp rất chậm), có thì 79 ms.
- Chưa thử card AMD/Intel (không có máy): kích thước subgroup được lấy từ card, nhưng chưa kiểm chứng. (Bản 16/12 cấp phát vùng nhớ mới mỗi lần gọi; từ 17/12 vùng nhớ được dùng lại, xem trên.)

## Chưa làm / hạn chế
- Chưa so với cuBLAS/cutlass int8; chưa đo card khác; đường tensor chỉ mới thử trên sm_89.
- Đường Vulkan chưa thử ngoài RTX 4070.
- Nhân tensor còn dư địa tối ưu; f16 tùy chọn xem [f16_matmul.md](f16_matmul.md).
