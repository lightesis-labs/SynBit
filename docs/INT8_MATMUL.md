# Nhân ma trận int8 (tensor core và đường chạy khắp nơi)

`synbit/int8_matmul.py` nhân hai ma trận số nguyên 8 bit (`int8`) và cho kết quả `int32`.

```python
from synbit.int8_matmul import matmul_int8
c = matmul_int8(a, b)                    # a: (M, K) int8, b: (K, N) int8 -> (M, N) int32
c = matmul_int8(a, b, backend="vulkan")  # ép một đường: "tensor", "gpu", "vulkan", "cpu", "numpy"
```

Mặc định (`backend="auto"`) thử lần lượt: **tensor core CUDA** (card NVIDIA từ Ampere, sm_80, trở lên) → **ma trận hợp tác Vulkan** (card có `VK_KHR_cooperative_matrix` int8, kể cả máy không có CUDA) → **chương trình SynBit dùng `dot4`** (chạy trên card/Vulkan/CPU bất kỳ) → NumPy. Ma trận quá lớn (một vùng nhớ từ 2 GiB trở lên) rơi về NumPy.

## Vì sao đây là đường mặc định, không phải lựa chọn

Phép tính là số nguyên nên thứ tự cộng không làm đổi kết quả. Tensor core, chương trình `dot4` và NumPy cho **cùng từng giá trị**, kể cả khi tổng vượt `int32` (cùng cuốn vòng). Theo quy tắc dự án, một tăng tốc giữ nguyên kết quả thì vào đường mặc định. Số thực (f16, f32) thì khác: thứ tự cộng đổi kết quả, nên nếu thêm sẽ là lựa chọn bật khi chạy.

## Đường tensor core

- Nhân `i8mm`: mỗi khối 128 luồng tính một ô 64×64; mỗi warp (32 luồng) tính ô 32×32 bằng lệnh `mma.m16n8k32`, mỗi bước K có hai nhịp k32. Dữ liệu đi qua vùng nhớ dùng chung, mỗi hàng đệm 20 từ để tránh đụng bank.
- Nhân `i8prep` đệm số 0 và chuyển vị B **ngay trên card**. Đệm số 0 không đổi kết quả.
- Nhân ghi kết quả đã cắt đúng M×N, nên máy chủ không phải sao chép lại.
- Cả hai nhân kiểm độ dài từng vùng nhớ một lần ở đầu; sai thì ghi mã lỗi 1 và không đọc hay ghi gì (có kiểm thử ép khai sai kích thước).

**Bài học (cái làm 4096² chậm 700 ms ở bản đầu):** không phải nhân chậm mà là máy chủ. Chuyển vị B kiểu int8 bằng NumPy mất ~110–124 ms ở 4096², cộng ~11 ms cắt kết quả và ~6 ms đệm. Chuyển phần đó lên card thì trọn gói còn ~43 ms.

## Đường chạy khắp nơi (`dot4`)

Một chương trình SynBit thường, mỗi luồng một phần tử kết quả, mỗi bước gom 4 số int8 bằng lệnh `dot4`. Chạy trên CPU, Vulkan và CUDA không cần tensor core, và không đổi định dạng chương trình. K được đệm cho chia hết cho 4.

## f16 (lựa chọn bật khi chạy)

`synbit/f16_matmul.py`: `matmul_f16(a, b)` nhân f16 ra f32 bằng tensor core (CUDA sm_80+). Khác int8, kết quả có thể lệch NumPy vài đơn vị cuối, nên theo quy tắc dự án **không bao giờ là đường mặc định**: phải gọi rõ, không có card đủ đời thì báo lỗi (không âm thầm chuyển sang CPU), và không lưu trong chương trình. Cùng card, cùng cỡ, cùng dữ liệu thì lặp lại giống từng bit; số nguyên nhỏ khớp NumPy từng bit. Hàm `error_bound` cho cận sai số từng ô. Số đo: [results/f16_matmul.md](../results/f16_matmul.md).

## Vulkan cooperative matrix (đã vào lõi)

`rust/src/coop.rs`: tensor core qua Vulkan, chạy đúng từng giá trị như NumPy. Dùng: `matmul_int8(a, b, backend="coop")`; `coop_ready()` trả tên card hoặc `None`. Ở chế độ tự động, không có thì tự rơi sang `dot4`. Với lõi dựng ở thư mục riêng, đặt `SYNBIT_CORE_LIBRARY` trỏ tới DLL đó (lõi mặc định phải được dựng lại mới có đường này). Số đo và bẫy: [results/int8_matmul.md](../results/int8_matmul.md)

## Phạm vi và giới hạn

- Tensor core là phép cấp cao gọi từ Python, **chưa phải lệnh trong bộ lệnh SynBit**: tensor core chạy theo cả nhóm 32 luồng, còn mô hình SynBit là mỗi luồng một phần tử; thêm lệnh nhóm cần thiết kế lại ngữ nghĩa cho CPU và Vulkan.
- Đường cooperative matrix mới thử trên RTX 4070; chưa có số đo trên AMD/Intel.
- Chỉ đo trên một máy (RTX 4070); chưa so với cuBLAS/cutlass; nhân tensor còn dư địa tối ưu (cp.async, ô lớn hơn, tải vector).

## Kiểm thử và số đo

`tests/test_int8_matmul.py` (10 bài) và `tests/test_f16_matmul.py` (9 bài): cạnh lẻ, giá trị cực trị, tràn int32 với K=140.000, ma trận rỗng, khai sai kích thước, đường `dot4` trên mọi backend có sẵn (K không chia hết cho 4), cực trị trên CPU, backend lạ bị từ chối, chạy khi không có card. Số đo và cách chạy lại: [results/int8_matmul.md](../results/int8_matmul.md).
