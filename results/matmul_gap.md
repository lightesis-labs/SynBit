# Vùng nhớ dùng chung có đáng thêm vào SynBit không (đo ngày 2026-12-13)

Câu hỏi: nếu SynBit cho một nhóm luồng dùng chung một vùng nhớ nhanh trên card (shared memory),
nhân ma trận nhanh lên bao nhiêu, và kết quả có còn **giống hệt từng bit** không?

## Cách đo

- Nhân hai ma trận số thực 32 bit, vuông, cạnh 1024 và 2048, hạt giống 2026.
- Bốn bản trên cùng card, cùng dữ liệu:
  - `synbit`: kernel SynBit hiện tại, mỗi luồng tính một ô (có kiểm tra ngoài mảng và giới hạn vòng lặp).
  - `naive`: CUDA viết tay, cùng vòng lặp, không kiểm tra, không gộp nhân-cộng.
  - `tiled`: CUDA viết tay, chia ô 16×16 rồi chép vào vùng nhớ dùng chung; **giữ nguyên thứ tự cộng**, không gộp nhân-cộng.
  - `tiled_fma`: như `tiled` nhưng cho gộp nhân-cộng (chế độ nhanh).
- Trung vị 15 lần chạy kernel trần (dữ liệu nằm sẵn trên card), 3 vòng đổi thứ tự, lấy trung vị.
- RTX 4070, driver 610.88, Windows 11, Python 3.12.12, NVRTC 12.9. Máy dùng chung (lúc bắt đầu card rảnh 3%).

## Kết quả

| Cạnh | Bản | ms | TFLOP/s | Số ô khác SynBit |
|---|---|---:|---:|---:|
| 1024 | synbit | 2,68 | 0,80 | — |
| 1024 | naive | 2,67 | 0,81 | 0 |
| 1024 | tiled | **0,93** | 2,31 | **0** |
| 1024 | tiled_fma | 0,94 | 2,30 | 346.106 / 1.048.576 |
| 2048 | synbit | 21,3 | 0,81 | — |
| 2048 | naive | 20,6 | 0,83 | 0 |
| 2048 | tiled | **6,58** | 2,61 | **0** |
| 2048 | tiled_fma | 6,59 | 2,61 | 1.378.713 / 4.194.304 |

## Rút ra

- **Lớp an toàn của SynBit gần như không tốn gì** ở bài này: SynBit chậm hơn bản viết tay không kiểm tra chỉ 0–3%.
- **Vùng nhớ dùng chung nhanh hơn 2,9–3,2 lần mà kết quả vẫn giống hệt từng bit**, vì mỗi ô vẫn cộng theo đúng thứ tự cũ.
  Đây là loại tăng tốc nên đặt ở chế độ mặc định.
- **Gộp nhân-cộng không nhanh hơn chút nào** ở đây (bài bị chặn bởi việc đọc bộ nhớ), lại làm khác khoảng 1/3 số ô.
- Còn cách xa giới hạn của card: RTX 4070 tính được khoảng 29 TFLOP/s số thực 32 bit; bản chia ô đơn giản mới đạt
  khoảng 9%. Thư viện của NVIDIA (cuBLAS) không có sẵn trên máy nên **chưa đo**; thường thư viện đạt 50–70% giới hạn,
  tức có thể còn nhanh hơn bản chia ô khoảng 6–8 lần (ước tính). Thư viện đó không giữ thứ tự cộng cố định.

## Giới hạn

- Một bài, một card, chỉ CUDA. Chưa thử Vulkan (có vùng nhớ dùng chung tương tự) và bản CPU đối chiếu cho kiểu kernel
  chia ô.
- Bản chia ô là dạng cơ bản (16×16, mỗi luồng một ô); các mẹo mạnh hơn (mỗi luồng nhiều ô, đọc trước) chưa thử.
- Cạnh phải là bội của 16.

## Chạy lại

```powershell
.venv-duel\Scripts\python bench\matmul_gap_bench.py
```

Số đầy đủ: `results/matmul_gap.json`.

## Cập nhật 2026-12-14: khoảng cách này đã được thu hẹp bởi lõi mặc định, và thử thêm lõi vùng nhớ dùng chung không lợi

Cùng card (RTX 4070, driver 610.88), cùng dữ liệu (hạt giống 2026), chỉ đo kernel, dữ liệu sẵn trên card, trung vị 15 lần, máy dùng chung. Mã: `experiments/matmul_shared/try2x2.py` (chạy bằng `.venv-duel\Scripts\python`).

| Cạnh | Lõi mặc định của `synbit.ndarray` (mỗi luồng khối 4×4, thanh ghi) | Lõi chia ô 32×32 + vùng nhớ dùng chung, mỗi luồng 2×2 (thử) | CUDA viết tay chia ô 16×16 (bảng trên) | Ô khác nhau |
|---|---:|---:|---:|---:|
| 1024 | 0,85 ms (2,5 TFLOP/s) | 0,83 ms | 0,83–0,93 ms | 0 |
| 2048 | 4,95 ms (3,5 TFLOP/s) | 5,68 ms | 6,52–6,58 ms | 0 |

- Lõi mặc định đã có từ trước (`_tiled_source`, dùng khi kết quả ≥ 2^20 ô, `verify=False`, chạy trên card). Nó **ngang hoặc nhanh hơn** bản CUDA viết tay chia ô 16×16 và vẫn **giống từng bit** với lõi mỗi luồng một ô. Câu "SynBit còn thua 3 lần" ở trên chỉ đúng với lõi mỗi luồng một ô (cột `synbit` của bảng đầu), không đúng với đường mặc định của `ndarray` hiện nay.
- Lõi vùng nhớ dùng chung 32×32 (mỗi luồng 2×2 ô, thêm kẹp chỉ số cho kích thước lẻ) **không nhanh hơn** lõi 4×4 trên thanh ghi (1024: 0,83 so 0,85; 2048: 5,68 so 4,95 ms, chậm hơn 15%), và đo cả đường `@` (gồm tải kết quả) cho CUDA và Vulkan thì cũng ngang hoặc chậm hơn. Vì vậy **không đưa vào đường mặc định**; giữ ở dạng thí nghiệm. Lý do: mỗi lần đọc/ghi vùng chung vẫn kèm kiểm tra chỉ số, còn lõi 4×4 dùng lại dữ liệu ngay trong thanh ghi nên không cần.
- Còn xa giới hạn card (~29 TFLOP/s, đạt khoảng 12%); cuBLAS vẫn chưa đo (không có trên máy). Hướng chưa thử: đọc trước (double buffering), bỏ kiểm tra chỉ số khi chứng minh được an toàn.

### Cập nhật 2026-12-14 (2): giới hạn thanh ghi 256, mỗi luồng khối 7×7

Định dạng chương trình phiên bản 6 cho tới 256 thanh ghi nên lõi chia ô lớn hơn dịch được. Kernel trần, CUDA, RTX 4070, giống từng bit với 4×4 (`experiments/matmul_shared/bigger_tiles.py [cạnh]`):

| Cạnh | 4×4 (63 thanh ghi) | 5×5 (62) | 6×6 (78) | 7×7 (97) | 8×8 (118) |
|---|---:|---:|---:|---:|---:|
| 1024 | 0,865 ms | 0,821 | 0,854 | **0,545** | 0,655 |
| 2048 | 5,352 | 4,439 | 3,802 | **3,480** | 3,503 |
| 4096 | 44,09 | 41,19 | 38,44 | 31,99 | **30,25** |

- Lõi mặc định đổi sang 7×7 (`synbit/ndarray.py`, `TILE`): nhanh hơn 4×4 khoảng 37% ở 1024², 35% ở 2048², 27% ở 4096² (4,3 TFLOP/s ở 4096²). 8×8 nhỉnh hơn ở cạnh rất lớn, nhưng kém ở 1024 nên chọn 7.
- Qua đường `@` có tải kết quả (`tile_size_ab.py`): CUDA 1024: 2,29 → 1,99 ms; 1500: 5,11 → 4,61; 2048: 10,33 → 8,40; 3000: 28,2 → 25,1. Vulkan ngang hoặc hơi nhanh hơn (3000: 61,0 → 53,7), 2048 lệch dưới 3%.
- Bây giờ nhanh hơn CUDA viết tay chia ô 16×16 (1024: 0,83–0,93; 2048: 6,5 ms) mà vẫn có kiểm tra biên, ngân sách vòng lặp và kết quả giống từng bit.
