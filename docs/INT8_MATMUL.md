# Nhân ma trận số nguyên nhỏ: int8, int4 (tensor core và đường chạy khắp nơi)

`synbit/int8_matmul.py` nhân hai ma trận số nguyên 8 bit (`int8`) hoặc 4 bit và cho kết quả `int32`.

```python
from synbit.int8_matmul import matmul_int8, matmul_int4, Weights
c = matmul_int8(a, b)                    # a: (M, K) int8, b: (K, N) int8 -> (M, N) int32
c = matmul_int8(a, b, backend="vulkan")  # ép một đường: "tensor", "coop", "gpu", "vulkan", "cpu", "numpy"
c = matmul_int4(a, b)                    # giá trị trong [-8, 7] (vẫn là mảng int8); ngoài khoảng -> ValueError
with Weights(b, bits=4) as w:            # giữ B trên card, mỗi lần chỉ gửi A lên
    c = w.matmul(a)

from synbit.int8_matmul import Requant, prune_2_4, is_2_4, freivalds, ResultMismatch
y = matmul_int8(a, b, requant=Requant(mult, shift, bias, lo=0))   # ra int8 ngay trên card (lo=0: relu)
c = matmul_int8(a, b, verify=True)                                # kiểm nhanh kết quả, sai -> ResultMismatch
with Weights(prune_2_4(b), sparse=True) as w:                     # trọng số thưa 2:4
    y = w.matmul(a, requant=Requant(mult, shift), verify=True)
ok = freivalds(a, b, c)                                           # tự kiểm một kết quả có sẵn (True/False)
```

## Bốn kỹ thuật thêm ngày 2026-12-17

Cả bốn đều giữ kết quả **đúng từng giá trị** như NumPy trên mọi đường, nên nằm trong đường mặc định (gọi khi cần, không phải lựa chọn làm đổi kết quả). Số đo: [results/int8_matmul.md](../results/int8_matmul.md).

### 1. Lượng tử lại ngay trên card (`requant=Requant(...)`)

Mô hình AI int8 thường lấy kết quả int32, cộng bias, nhân hệ số rồi đổi lại về int8 cho lớp sau. Làm việc đó ngay trong nhân (trước khi ghi ra bộ nhớ) thì card chỉ ghi và chép về **1 byte thay vì 4 byte** mỗi ô. Quy tắc (theo từng cột n, giống hệt trên mọi đường):

- `s = c + bias` cộng int32, tràn thì cuốn vòng như NumPy;
- `y = kẹp((s * mult + 2^(shift-1)) >> shift, lo, hi)`, tính bằng số nguyên 64 bit nên không tràn (|s·mult| ≤ 2^62); dịch phải là dịch số học, tức làm tròn nửa lên; `shift = 0` thì không cộng gì;
- `mult`, `bias` là int32; `shift` trong [0, 62]; mỗi cái là một số chung hay mảng dài N; `lo`, `hi` trong [-128, 127], `lo = 0` là relu.

`Requant.apply(c)` là bản đối chiếu NumPy; kiểm thử còn có bản thứ hai viết bằng số nguyên Python thuần. Không dùng số thực để không phụ thuộc cách làm tròn của từng máy. Card nhớ bảng tham số đã gửi lên và chỉ gửi lại khi bảng đổi (ở M nhỏ, gửi 48 KB mỗi lần tốn hơn phần chép về tiết kiệm được).

### 2. Nạp trước (cp.async) và cỡ ô tự chọn

Nhân dày dùng hai tầng vùng nhớ chung: trong lúc tensor core nhân tầng K này, lệnh `cp.async` đã chép tầng kế tiếp từ bộ nhớ chính, luồng không phải đứng chờ. Mỗi khối 256 luồng tính ô **128×128**; nếu số ô không lấp đầy card một lượt (hỏi driver: số khối chạy cùng lúc mỗi SM × số SM) thì dùng ô **64×128** để có gấp đôi số khối (M nhỏ, như suy luận mô hình từng ít câu).

**Bài học:**
- Mảng cộng dồn của mỗi luồng phải được trình dịch trải hết vòng lặp (`#pragma unroll`); không thì nó bị đẩy ra bộ nhớ cục bộ (chậm), mất ~1,5 lần. Kiểm bằng cách hỏi driver số thanh ghi và số byte bộ nhớ cục bộ của nhân (phải là 0).
- `cp.async.ca` (đi qua bộ đệm L1) nhanh hơn `.cg` (bỏ qua L1) ~40% ở 4096³: các khối cạnh nhau trên cùng SM đọc chung hàng.
- Không có lợi (đã thử, đã bỏ): 3 hay 4 tầng nạp trước, ô 64×64 có cp.async, `ldmatrix`, ô 256 luồng cho bản thưa.

### 3. Trọng số thưa 2:4 (`Weights(b, sparse=True)`)

Tensor core từ Ampere có lệnh `mma.sp`: nếu trong mỗi nhóm 4 số liền nhau theo K có tối đa 2 số khác 0, card chỉ đọc 2 số đó kèm chỉ số và bỏ qua số 0. `prune_2_4(b)` cắt trọng số về mẫu đó (giữ 2 số có trị tuyệt đối lớn nhất mỗi nhóm; bằng nhau thì số đứng trước); `is_2_4(b)` kiểm. Cắt tỉa làm đổi mô hình (người dùng quyết định), nhưng nhân với trọng số đã cắt thì vẫn đúng từng giá trị như NumPy. Chỉ int8; ma trận không theo mẫu thì `ValueError`.

- Bố cục nén (mỗi hàng n của Bᵀ, mỗi 128 số theo K): 64 byte giá trị (nhóm j ở byte 2j, 2j+1, chỉ số nhỏ trước) rồi 4 từ chỉ số (từ h, nửa byte j là nhóm 8h+j = idx0 | idx1<<2). Trọng số là toán hạng trái của lệnh nên nhân tính Cᵀ = Ws·Aᵀ. Khoá theo tài liệu PTX 8.5 và mã CUTLASS `mma_sparse_sm80.h`.
- **Trên Vulkan** (`backend="coop"`): Vulkan không có lệnh nhân thưa. Các phần mở rộng ma trận hợp tác ([VK_KHR_cooperative_matrix](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html), [VK_NV_cooperative_matrix2](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_cooperative_matrix2.html), [VK_EXT_cooperative_matrix_maintenance1](https://www.phoronix.com/news/Vulkan-1.4.359)) chỉ có nhân dày. Vì vậy B được giữ **nén** trên card (5/8 số byte, bớt 37,5%), và một nhân thứ hai tự bung mỗi bước K vào vùng nhớ dùng chung của nhóm luồng rồi nhân dày như thường. Phép tính số nguyên giống hệt, nên kết quả giống từng giá trị.
  - Bố cục: mỗi bước K (32 hàng) và mỗi cột c có 5 từ 32 bit; từ thứ j ở vị trí `(bước·5 + j)·N + c`. Từ 0..3 chứa 2 giá trị đã giữ của nhóm 2j và 2j+1 (mỗi nhóm 2 byte). Từ 4 là chỉ số: nhóm g dùng 4 bit từ bit 4g (2 bit hàng của số đầu, 2 bit hàng của số sau). Nhóm chỉ có một số khác 0 thì lặp hàng với giá trị 0; nhóm toàn 0 cho 0.
  - Nhân bung: mỗi luồng lo vài cột, đọc 5 từ, ghép thành 8 từ dày (4 byte mỗi nhóm), ghi vào vùng chung; một rào chặn (barrier) mỗi bước. Vùng chung có hai nửa xen nhau theo bước chẵn/lẻ (4 KB ở ô 4×4), nên một rào chặn là đủ.
  - Bẫy: `OpCooperativeMatrixLoadKHR` từ con trỏ vùng chung kiểu u32 tính bước nhảy (stride) theo số **u32**, không theo byte (đã kiểm bằng kết quả).
  - Lõi Rust tự kiểm mẫu 2:4 khi nhận B nén và báo cột, hàng sai.
  - Số đo: nhân nhanh hơn 15–23% so với B dày ở cùng ô (xem [results/int8_matmul.md](../results/int8_matmul.md)). Chưa tách được tốc độ đến từ việc đọc ít byte hơn hay từ việc đi qua vùng nhớ chung.
- Không có tensor core hay Vulkan: Weights thưa vẫn chạy đúng trên các đường khác (dùng B đầy đủ).

### 4. Kiểm nhanh kết quả (Freivalds, `verify=True`)

Lỗi phần cứng (bộ nhớ, ép xung, nhiệt) có thể làm sai một ô mà không ai biết. Tính lại cả phép nhân tốn bằng chính phép nhân; phép kiểm Freivalds chỉ tốn O(MK + KN + MN): rút hai vectơ ngẫu nhiên r, so `A·(B·r)` với `C·r`.

- Tính bằng số 64 bit cuốn vòng (mod 2^64). Khi tích không tràn int32 (K ≤ 131071 với int8, K ≤ 33554431 với int4) thì mỗi sai khác e của một ô có 0 < |e| < 2^32, nên mỗi vectơ bỏ sót với xác suất ≤ 2^-33, hai vectơ ≤ **2^-66**. K lớn hơn thì `verify=True` báo `ValueError` thay vì kiểm hờ.
- Trên card: B·r tính một lần lúc tạo `Weights` (hay ngay khi B vừa lên card), A·u và C·r tính bằng hai nhân nhỏ trên card; chỉ chép về 2×2M số để so. Sai thì `ResultMismatch`. Kiểm phép nhân int32 (trước bước lượng tử lại).
- Có kiểm thử cố ý lật một bit kết quả trên card: không có `verify` thì sai lọt qua; có thì bị bắt ở mọi đường (dày, int4, lượng tử lại, giữ trên card, 2:4).

## Ít chép qua lại hơn (giữ dữ liệu trên card)

- **`Weights(b)`**: B (thường là trọng số mô hình) được gửi lên, đệm và chuyển vị một lần, rồi nằm yên trên card. Mỗi lần `matmul(a)` chỉ gửi A và lấy C về. Chạy trên tensor core, Vulkan, hoặc (không có card) giữ B ở máy chủ cho các đường khác. `close()` hay `with` để trả vùng nhớ.
- **Vùng nhớ dùng lại**: vùng trên card (CUDA) và vùng tạm của Vulkan chỉ lớn lên, không cấp phát lại mỗi lần gọi. `release_buffers()` trả hết. Có kiểm thử lớn → nhỏ → lớn để chắc vùng dùng lại không còn số cũ làm sai.
- **Chép gọn**: chỉ gửi đúng số byte thật; phần đệm số 0 được làm trên card. Vulkan chép kết quả về từng hàng thật khi cạnh N không chia hết cho 64 (không kéo cả phần đệm).
- **Không chép thêm kết quả**: mảng tải về từ CUDA đã thuộc người gọi (vùng nhớ ghim, được trả lại kho khi mảng bị bỏ). Bỏ một lần `.copy()` thừa làm 4096² trọn gói từ ~44 xuống ~23 ms: chép 64 MB vào bộ nhớ mới tốn ~15 ms vì hệ điều hành phải cấp từng trang lần đầu.

## int4 (số 4 bit, vẫn chính xác)

Tensor core nhân 4 bit (`mma.m16n8k64.s4`) nhanh gần gấp đôi 8 bit, dữ liệu trên card nhỏ một nửa. Kết quả vẫn là số nguyên chính xác nên **nằm trong đường mặc định**, cùng từng giá trị với NumPy. Hai số 4 bit gói vào một byte ngay trên card (`i4prep`): nửa thấp là chỉ số k chẵn. Nhân `i8mm`/`i4mm` là một khuôn chung: với cùng số byte mỗi hàng, cách xếp dữ liệu vào lệnh `mma` của s4 k64 và s8 k32 giống hệt nhau theo từ 32 bit. Giá trị ngoài [-8, 7]: trên card thì nhân đệm ghi mã lỗi 2 → `ValueError`; ở đường khác thì máy chủ kiểm trước. Không có tensor core thì int4 chạy đúng các đường của int8.

## Tự chọn cỡ ô theo máy và cỡ kết quả (Vulkan)

Mỗi nhóm luồng Vulkan tính một khối (16·tm)×(16·tn), tm, tn ∈ {1, 2, 4}. Ô tốt nhất đổi theo **hình của kết quả** (M hàng × N cột), không theo K: kết quả ít hàng hợp ô dẹt 2×4, kết quả rất nhỏ hợp ô 1×1, kết quả lớn hợp 4×4. Vì vậy ô được chọn cho từng **lớp cỡ** `shape_class(m, n)`: số khối 64 hàng và 64 cột làm tròn lên lũy thừa 2, từ 4096 trở lên chung một lớp (tối đa 7 × 7 = 49 lớp). Lần đầu gặp một lớp trên một card, `tune_coop()` đo cả 9 cỡ ở hình đại diện của lớp (K = `TUNE_K` = 1024, đồng hồ của card), kiểm mọi cỡ cho cùng từng giá trị, chọn cỡ nhanh nhất và ghi nhớ theo tên card và lớp vào `coop_tiles.json` (thư mục `SYNBIT_CACHE_DIR` hoặc thư mục dữ liệu SynBit; tệp kiểu cũ một ô cho cả card thì bỏ và đo lại). Lần đo này tốn 27 ms (lớp nhỏ) đến ~0,9 s (lớp 4096×4096) một lần cho mỗi lớp trên mỗi card; muốn tránh thì gọi trước `tune_coop(m=..., n=...)` cho các cỡ sẽ dùng. Đặt ô rồi nhân nằm trong một khoá nên luồng khác không chen vào giữa (chen vào cũng chỉ chậm, không sai: mọi ô cho cùng kết quả). Đường 2:4 dùng chung bảng ô của đường dày (thứ hạng ô giống nhau ở các cỡ đã đo). Đặt `SYNBIT_COOP_TILE=4x2` để ép một cỡ. **Bẫy đo:** card nghỉ ở xung nhịp thấp và tăng dần khi bận; đo lần lượt từng cỡ thì cỡ đo sau được lợi (lần đầu ra 1×1 2,8 ms thay vì 0,24 ms). Vì vậy đo xen kẽ theo vòng sau một vòng nóng máy. `coop_last_times()` cho thời gian từng bước của lần nhân Vulkan gần nhất: chuẩn bị, gửi lên, nhân, chép về (đồng hồ card), đọc ra, chờ.

Mặc định (`backend="auto"`) thử lần lượt: **tensor core CUDA** (card NVIDIA từ Ampere, sm_80, trở lên) → **ma trận hợp tác Vulkan** (card có `VK_KHR_cooperative_matrix` int8, kể cả máy không có CUDA) → **chương trình SynBit dùng `dot4`** (chạy trên card/Vulkan/CPU bất kỳ) → NumPy. Ma trận quá lớn (một vùng nhớ từ 2 GiB trở lên) rơi về NumPy.

## Vì sao đây là đường mặc định, không phải lựa chọn

Phép tính là số nguyên nên thứ tự cộng không làm đổi kết quả. Tensor core, chương trình `dot4` và NumPy cho **cùng từng giá trị**, kể cả khi tổng vượt `int32` (cùng cuốn vòng). Theo quy tắc dự án, một tăng tốc giữ nguyên kết quả thì vào đường mặc định. Số thực (f16, f32) thì khác: thứ tự cộng đổi kết quả, nên nếu thêm sẽ là lựa chọn bật khi chạy.

## Đường tensor core

- Nhân `i8mm`/`i4mm` (ô 128×128, 256 luồng) và `i8mm64`/`i4mm64` (ô 64×128): mỗi warp tính phần của mình bằng lệnh `mma.m16n8k32` (int8) hay `mma.m16n8k64` (int4); `s8mm` là bản thưa 2:4 (ô 64×128, 128 luồng). Dữ liệu đi qua vùng nhớ dùng chung, mỗi hàng đệm 20 từ để tránh đụng bank, nạp trước bằng `cp.async` (xem trên).
- Nhân `i8prep` đệm số 0 và chuyển vị B **ngay trên card**. Đệm số 0 không đổi kết quả.
- Nhân ghi kết quả đã cắt đúng M×N, nên máy chủ không phải sao chép lại.
- Mọi nhân kiểm độ dài từng vùng nhớ một lần ở đầu (kể cả vùng kết quả int8 và bảng lượng tử lại; `shift` > 62 cũng bị từ chối); sai thì ghi mã lỗi 1 và không đọc hay ghi gì (có kiểm thử ép khai sai kích thước).

**Bài học (cái làm 4096² chậm 700 ms ở bản đầu):** không phải nhân chậm mà là máy chủ. Chuyển vị B kiểu int8 bằng NumPy mất ~110–124 ms ở 4096², cộng ~11 ms cắt kết quả và ~6 ms đệm. Chuyển phần đó lên card thì trọn gói còn ~43 ms.

## Đường chạy khắp nơi (`dot4`)

Một chương trình SynBit thường, mỗi luồng một phần tử kết quả, mỗi bước gom 4 số int8 bằng lệnh `dot4`. Chạy trên CPU, Vulkan và CUDA không cần tensor core, và không đổi định dạng chương trình. K được đệm cho chia hết cho 4.

## f16 (lựa chọn bật khi chạy)

`synbit/f16_matmul.py`: `matmul_f16(a, b)` nhân f16 ra f32 bằng tensor core (CUDA sm_80+). Khác int8, kết quả có thể lệch NumPy vài đơn vị cuối, nên theo quy tắc dự án **không bao giờ là đường mặc định**: phải gọi rõ, không có card đủ đời thì báo lỗi (không âm thầm chuyển sang CPU), và không lưu trong chương trình. Cùng card, cùng cỡ, cùng dữ liệu thì lặp lại giống từng bit; số nguyên nhỏ khớp NumPy từng bit. Hàm `error_bound` cho cận sai số từng ô. Số đo: [results/f16_matmul.md](../results/f16_matmul.md).

## Vulkan cooperative matrix (đã vào lõi)

`rust/src/coop.rs`: tensor core qua Vulkan, chạy đúng từng giá trị như NumPy. Dùng: `matmul_int8(a, b, backend="coop")`; `coop_ready()` trả tên card hoặc `None`. Ở chế độ tự động, không có thì tự rơi sang `dot4`. Lõi cũ chưa có hàm `synbit_coop_weights_2_4` được coi là không hỗ trợ (đường tự động bỏ qua). Lõi giữ một thiết bị Vulkan mỗi card, vùng tạm dùng lại, B thường trú (`synbit_coop_weights`, bản nén 2:4 `synbit_coop_weights_2_4`), và một bộ đếm thời gian của card (4 mốc) cho phần tách bước. Số đo và bẫy: [results/int8_matmul.md](../results/int8_matmul.md)

## Phạm vi và giới hạn

- Tensor core là phép cấp cao gọi từ Python, **chưa phải lệnh trong bộ lệnh SynBit**: tensor core chạy theo cả nhóm 32 luồng, còn mô hình SynBit là mỗi luồng một phần tử; thêm lệnh nhóm cần thiết kế lại ngữ nghĩa cho CPU và Vulkan.
- Đường cooperative matrix mới thử trên RTX 4070; chưa có số đo trên AMD/Intel.
- Chỉ đo trên một máy (RTX 4070); chưa so với cuBLAS/cutlass.
- Bản thưa 2:4 chỉ có int8; trên Vulkan chỉ bớt bộ nhớ và số byte đọc (không có lệnh nhân thưa nên số phép nhân không giảm); lượng tử lại và kiểm Freivalds trên Vulkan/dot4 làm ở máy chủ sau khi lấy int32 về (vẫn đúng từng giá trị, chỉ không giảm số byte chép).

## Kiểm thử và số đo

`tests/test_int8_matmul.py` (47 bài, gồm lượng tử lại cực trị và đối chiếu bằng số Python thuần, kiểm Freivalds bắt lỗi cố ý, bố cục 2:4 giải nén bằng tay, cả hai cỡ ô, 2:4 trên Vulkan với mọi cách đặt 0/1/2 số mỗi nhóm ở mọi cỡ ô và tràn int32, lõi từ chối B không theo mẫu) và `tests/test_f16_matmul.py` (9 bài): cạnh lẻ, giá trị cực trị, tràn int32 với K=140.000, ma trận rỗng, khai sai kích thước, đường `dot4` trên mọi backend có sẵn (K không chia hết cho 4), cực trị trên CPU, backend lạ bị từ chối, chạy khi không có card; int4 trên mọi đường (cạnh lẻ, cực trị −8/7, giá trị ngoài khoảng bị từ chối), `Weights` (đổi cỡ A liên tục, sai hình, dùng sau khi đóng), vùng nhớ dùng lại lớn → nhỏ → lớn, mọi cỡ ô Vulkan cùng kết quả, ghi nhớ cỡ ô theo card và biến ép cỡ ô, thời gian từng bước. Chưa thử int4 tràn int32 (cần K > 33 triệu). Số đo và cách chạy lại: [results/int8_matmul.md](../results/int8_matmul.md).
