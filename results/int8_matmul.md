# Nhân ma trận int8 (2026-12-16)

Mã: `synbit/int8_matmul.py`; đo: `bench/int8_matmul_bench.py`; kiểm thử: `tests/test_int8_matmul.py` (10 bài đạt). Giải thích: [docs/INT8_MATMUL.md](../docs/INT8_MATMUL.md).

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
- Chưa thử card AMD/Intel (không có máy): kích thước subgroup được lấy từ card, nhưng chưa kiểm chứng. Mỗi lần gọi cấp phát/giải phóng vùng nhớ mới (chưa giữ lại giữa các lần gọi).

## Chưa làm / hạn chế
- Chưa so với cuBLAS/cutlass int8; chưa đo card khác; đường tensor chỉ mới thử trên sm_89.
- Đường Vulkan chưa thử ngoài RTX 4070.
- Nhân tensor còn dư địa tối ưu; f16 tùy chọn xem [f16_matmul.md](f16_matmul.md).
