# Bản thử: dịch chương trình SynBit ra mã máy CPU (14/12/2026)

Đây là bản thử để quyết định có làm tiếp không. **Chưa gắn vào SynBit**, chỉ chạy trong ảnh Docker đo benchmark (Linux, x86-64 có AVX2, gcc 12.2).

## Cách làm

`native.py` đọc mã lệnh của chương trình SynBit, viết lại thành C rồi cho gcc dịch. Có bốn kiểu:

- `scalar`: mỗi luồng là một hàm C, chạy lần lượt trên từng nhân.
- `vector`: 8 luồng chạy chung trong thanh ghi AVX2. Luồng nào rẽ nhánh khác thì chờ, nhóm có vị trí lệnh thấp nhất chạy trước.
- `ispc8`, `ispc16` (thêm chiều 14/12): viết lại thành ngôn ngữ ISPC của Intel (`synbit/ispc_translate.py`, nay là đường chạy chính thức; số đo dưới đây lấy từ bản dịch đầu, trước khi sửa các lỗi ghi trong `docs/TONG_QUAN_KY_THUAT.md`), 8 hoặc 16 luồng chạy chung. Khác `vector` ở hai điểm: giữ lại cấu trúc vòng lặp và rẽ nhánh thay vì nhảy theo số lệnh, và giá trị nào giống nhau ở mọi luồng thì chỉ tính một lần. Chương trình không dựng lại được cấu trúc, hoặc có luồng ảnh hưởng nhau, tự chuyển sang `scalar`.

Giữ nguyên: kiểm tra truy cập ngoài mảng, giới hạn vòng lặp, số thực đúng chuẩn (không gộp nhân-cộng, không đổi thứ tự phép tính). Khi mã máy gặp lỗi, mảng được trả về như cũ rồi chạy lại bằng bộ chạy CPU sẵn có, nên thông báo lỗi giống hệt.

Không dịch: bộ nhớ chung theo nhóm và `BARRIER` (báo lỗi, không âm thầm chạy cách khác). Chương trình có luồng ảnh hưởng lẫn nhau chỉ chạy `scalar` trên một nhân.

## Kết quả (giây, cả tiến trình gồm mở Python và gcc dịch, trung vị 5 lần, 16 luồng)

i5-13600K qua WSL2. Số thô: `results/cpu_native.json`. Cột "bộ chạy cũ" lấy từ `results/benchgame.md` (đo cùng ngày, lượt khác).

| Bài | Rust | Mã máy `scalar` | Mã máy `vector` | Bộ chạy cũ | gcc dịch (scalar / vector) |
|---|---|---|---|---|---|
| mandelbrot 16000 | 0,21 | 2,68 | 2,50 | 50,3 | 0,26 / 0,39 |
| spectral-norm 5500 | 0,29 | 1,68 | 1,47 | 9,5 | 0,60 / 0,58 |
| fannkuch-redux 12 | 1,26 | 6,20 | **71,6** | 348 | 0,55 / 4,69 |

- **Lượt này đo khi máy còn nhiều tiến trình nền bị treo** (phát hiện sau, đã tắt), nên số tuyệt đối bị chậm đi. Số mới, đáng tin hơn, ở mục ISPC bên dưới: kiểu tốt nhất chậm hơn Rust khoảng 4–5 lần.
- So với bộ chạy cũ: nhanh hơn khoảng 6–56 lần (lấy kiểu tốt nhất).
- So với Rust: **còn chậm hơn khoảng 5–12 lần**. Ước đoán ban đầu (chậm 1,5–3 lần, thêm SIMD thì ngang) **đã sai**.
- Kết quả giống từng byte với SynBit trên card ở cả ba bài, cả hai kiểu. So với Rust: fannkuch trùng khớp; mandelbrot và spectral-norm lệch như bản chạy card (SynBit dùng f32, Rust dùng f64).

## Kiểm đúng sai

`check.py` sinh chương trình ngẫu nhiên (đủ lệnh được dịch, có rẽ nhánh, hết giới hạn vòng lặp, truy cập ngoài mảng) rồi so với bộ chạy CPU. Ba lượt 150 chương trình (seed 1, 2, 3): 772 lượt chạy, 292 lượt có lỗi, **0 lệch**, 0 lệch bit NaN.

## Điều học được

- **gcc 12.2 `-O3` dịch sai** một số mã vector (seed 1, chương trình 108): `-O1`, `-O2` và `-O3 -fno-tree-slp-vectorize` cho đúng, `-O3` cho sai. Đã tắt bước SLP. Đây là kết luận từ thử bật/tắt cờ, chưa rút thành ví dụ nhỏ để báo gcc.
- Kiểu `vector` chung cho mọi chương trình **không đáng**: ở kernel đơn lẻ nhanh hơn `scalar` 1,4–2,2 lần (đo một luồng), nhưng fannkuch (rẽ nhánh nhiều) chậm hơn khoảng 11 lần.
- Đã thử và có ích: khi các làn tách nhau vẫn nhảy thẳng nếu không có làn nào chờ ở lệnh thấp hơn; đọc mảng bằng lệnh gom (gather) làm kernel spectral-norm một luồng từ 38 còn 23 ms.
- Chưa kiểm chứng, là giả thuyết cho chỗ chậm so với Rust: biến vector bị đẩy ra ngăn xếp; 8 làn cạnh nhau của mandelbrot xử lý 8 cụm điểm ảnh xa nhau nên lệch nhịp; phép trộn kết quả theo mặt nạ; Rust dùng mã SIMD viết tay đúng cho bài toán.

## ISPC: gần mã viết tay tới đâu

**Chỉ phần tính** (không tính mở Python và lúc dịch), một luồng, trung vị 9 lần, ms. "Viết tay" là `hand.c`: lệnh AVX2 viết tay, cùng phép tính f32, cùng thứ tự, không kiểm tra biên, không giới hạn vòng lặp. Kết quả mọi cột giống nhau từng bit. Số thô: `results/kernels.json`.

| Kernel | Viết tay | `ispc8` | `ispc16` | `scalar` |
|---|---|---|---|---|
| spectral-norm (nhân A, 5500) | 4,8 | 7,0 (chậm hơn 1,5 lần) | 26 | 53 |
| mandelbrot (4000) | 109 | 327 (chậm hơn 3 lần) | 432 | 941 |
| fannkuch (10) | chưa viết | 202 | 256 | **175** |

Ở 16 luồng, mandelbrot vẫn chậm hơn viết tay 3,1 lần; spectral-norm mỗi lượt chỉ khoảng 1 ms nên số dao động mạnh, không dùng để kết luận.

**Cả tiến trình** (giây, trung vị 5 lần, 16 luồng, gồm mở Python và lúc dịch). Số thô: `results/cpu_native_ispc.json`. Đo lượt khác bảng trên cùng nên cột Rust khác; chỉ so trong cùng bảng.

| Bài | Rust | `scalar` | `ispc8` | `ispc16` | Riêng lúc dịch (`ispc8`) |
|---|---|---|---|---|---|
| mandelbrot 16000 | 0,18 | 2,41 | **0,96** | 1,06 | 0,25 |
| spectral-norm 5500 | 0,17 | 0,93 | **0,85** | 1,50 | 0,43 |
| fannkuch-redux 12 | 0,91 | **3,73** | 6,10 | 9,52 | 0,37 |

Cả ba bài, cả ba kiểu đều giống từng byte với SynBit trên card.

- ISPC rất hợp bài tính đều (spectral-norm nhanh hơn `scalar` 7,5 lần ở phần tính), khá hợp mandelbrot (2,9 lần), **không hợp bài rẽ nhánh nhiều** (fannkuch chậm hơn `scalar`). Nếu làm thật phải chọn kiểu theo từng chương trình.
- `ispc16` trên máy chỉ có AVX2 luôn thua `ispc8`.
- Với bài ngắn, mở Python và lúc dịch chiếm phần lớn thời gian. Lưu lại mã đã dịch sẽ bỏ được lúc dịch (chưa làm).

**Vì sao mandelbrot còn chậm 3 lần** (`ablate.py`, `results/ablate.json`, một luồng, ms): `ispc8` 325; bỏ giới hạn vòng lặp 325; viết tay 108; viết tay nhưng giữ nguyên giá trị của làn đã dừng như ISPC 226.

- Giới hạn vòng lặp **không tốn gì** đo được.
- Riêng việc giữ giá trị của làn đã dừng làm bản viết tay chậm đi 2,1 lần. Người viết tay bỏ được vì biết làn đã dừng không cần các giá trị đó nữa. Phần chênh còn lại (226 → 325) chưa tách.
- Giả thuyết trước đây "mỗi luồng ôm 32 điểm ảnh nên các làn lệch nhịp" **sai**: cho mỗi luồng một điểm ảnh (`mandel_pixel`) vẫn 341 ms.

**An toàn.** Cả nhóm luồng dùng chung một bộ đếm vòng lặp. Hết bộ đếm hoặc truy cập ngoài mảng thì chạy lại bằng bộ chạy CPU sẵn có để lấy đúng kết quả hoặc đúng lỗi. Số lần báo nhầm được đếm ở `native.false_alarms`.

**Kiểm đúng sai.** `check.py` thêm chương trình có vòng lặp lồng nhau (cứ hai chương trình có một). Seed 2 và 3, mỗi seed 120 chương trình, cả bốn kiểu: 876 lượt, 284 lượt có lỗi, 0 lệch, 0 báo nhầm. Seed 1 chỉ hai kiểu ISPC: 218 lượt, 0 lệch.

## Vulkan trên CPU (lavapipe): đã rõ lỗi và đã chặn

Chạy đường Vulkan của SynBit trên lavapipe 22.3.6 (`lavapipe.py`) từng cho fannkuch-12 **sai mà không báo lỗi** (2101631 / 63, đúng là 3968050 / 65). Thời gian lúc đó: mandelbrot 2,64 s, spectral-norm 2,98 s, fannkuch 4,08 s.

**Nguyên nhân (xác nhận hai cách).** Mesa trước 25.0 tự cắt vòng lặp: mỗi luồng chỉ được khoảng 65535 vòng, cộng dồn mọi vòng lặp, quá thì dừng mà không báo.

- Đo: một vòng lặp đếm đúng tới 65535 rồi đứng ở đó.
- Mã nguồn Mesa: hằng `LP_MAX_TGSI_LOOP_ITERATIONS 65535` và biến `loop_limiter` có ở 22.3.6, 24.1.7, 24.2.0, 24.2.8, 24.3.0, 24.3.4; không còn ở 25.0.0, 25.1.0, 25.2.0, 25.2.8.

**Cách chặn (đã đưa vào lõi SynBit).** Trước chương trình có vòng lặp đầu tiên, SynBit chạy một vòng lặp dài 262144 bước trên thiết bị rồi so đáp số. Thiết bị cắt sớm thì từ chối mọi chương trình có vòng lặp, báo rõ phải cập nhật driver hoặc đổi đường chạy. Không dựa vào tên driver. Chương trình không có vòng lặp vẫn chạy.

- Giá: một lần cho mỗi tiến trình và mỗi thiết bị, khoảng 7,5 ms trên RTX 4070, 23 ms trên lavapipe 25.0.7.
- Giới hạn: thiết bị cắt sau hơn 262144 vòng sẽ không bị phát hiện. Chưa biết driver nào như vậy.
- Kiểm thử: `tests/test_vulkan_cpu_device.py`, đạt 9/9 trên RTX 4070, lavapipe 22.3.6 (từ chối) và lavapipe 25.0.7 (chạy đúng).

## Chạy lại (từ thư mục gốc, Git Bash trên Windows)

```sh
export MSYS_NO_PATHCONV=1
run='docker run --rm --gpus all -v H:/SynBit:/src:ro -v H:/SynBit/experiments/cpu_native/results:/out -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/src -w /src/experiments/cpu_native synbit-benchgame'
$run python3 check.py --programs 150 --seed 1     # ~3 phút
$run python3 bench.py --modes scalar vector --out /out   # bảng đầu tiên
```

Các kiểu ISPC cần thêm chương trình `ispc` 1.32.0 (bản Linux chính thức ở trang phát hành `ispc/ispc` trên GitHub). Gắn vào container rồi chỉ đường bằng `SYNBIT_ISPC`:

```sh
# <ispc>: thư mục đã giải nén, có bin/ispc bên trong
run="${run% synbit-benchgame} -v <ispc>:/ispc:ro -e SYNBIT_ISPC=/ispc/bin/ispc synbit-benchgame"
$run python3 check.py --programs 120 --seed 2
$run python3 bench.py --name cpu_native_ispc.json --out /out
$run python3 kernel_bench.py --out /out/kernels.json
$run python3 ablate.py --out /out/ablate.json
```
