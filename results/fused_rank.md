# Xếp hạng embedding gộp một lượt (đo thử)

Mã: `bench/fused_rank_bench.py` (số thô: `results/fused_rank.json`). Lệnh: `.venv\Scripts\python -m bench.fused_rank_bench`. RTX 4070, seed 11, trung vị 7 lần. GPU dùng chung với phiên khác nên số dao động (dòng đầu 8 ms so 4 ms ở dòng hai cho cùng việc).

Phép tính: điểm = tích vô hướng + 0,5 / (1 + tuổi × 0,01); vector thuộc nhóm không được xem thì điểm -1e30. 500.000 vector × 768 chiều, 1000 nhóm quyền. Kết quả khớp **từng bit** với NumPy tính cùng thứ tự; top-10 trùng với cách lọc trước.

| Tỉ lệ được xem | Nhóm xếp | Synbit bỏ qua vector bị cấm | Synbit tính hết rồi che | NumPy tính hết (CPU) | NumPy lọc trước (CPU) |
|---|---|---:|---:|---:|---:|
| 100% | liền nhau | 8,0 ms* | 8,7 ms* | 151 ms | 2025 ms |
| 100% | xen kẽ | 4,0 | 3,9 | 88 | 2104 |
| 10% | liền nhau | 1,6 | 4,3 | 101 | 205 |
| 10% | xen kẽ | 6,1 | 10,5* | 106 | 164 |
| 1% | liền nhau | **0,27** | 4,3 | 107 | 24 |
| 1% | xen kẽ | 1,6 | 4,0 | 152 | 26 |

\* dòng nhiễu do card đang bị phiên khác dùng.

## Điều rút ra
1. Gộp công thức (độ mới, quyền) vào cùng lượt đọc gần như không tốn thêm: khoảng 4 ms cho 500K×768. Công thức tùy ý nằm gọn trong kernel, không cần thư viện hỗ trợ.
2. Lợi thật nằm ở **bỏ qua vector bị cấm trước khi đọc**: khi nhóm xếp liền nhau, 1% được xem còn 0,27 ms, nhanh ~15 lần so với tính hết. Khi nhóm xen kẽ chỉ nhanh ~2,5 lần vì một warp (32 luồng) chỉ tiết kiệm khi cả 32 vector đều bị cấm. Bài học: **lưu dữ liệu theo nhóm quyền** là đòn bẩy.
3. So với NumPy là so GPU với CPU, không phải so với FAISS-GPU/cuVS (chưa cài được trên Windows này). Đừng đọc đây là "hơn thị trường".

## Chưa đo / hạn chế
- Chưa so với FAISS/cuVS thật (cần Linux + CUDA); chưa chọn top-K trong kernel (hiện chép điểm về rồi chọn trên CPU).
- Nhiều truy vấn một lượt, nén int8/PQ chưa làm. Dữ liệu nhân tạo ngẫu nhiên, một seed.

## Chọn top-10 ngay trên card (đo thêm 2026-12-13)
Mã: `GpuTopK` trong `bench/fused_rank_bench.py`. Cách làm chính xác (không gần đúng): mỗi nhóm 64 điểm lấy một max trên card; ngưỡng = max nhóm lớn thứ k (k nhóm khác nhau đều có điểm ≥ ngưỡng nên điểm thứ k toàn cục ≥ ngưỡng); chỉ chép về các nhóm có max ≥ ngưỡng (quá 256 nhóm do hòa thì chép hết, vẫn đúng). Kết quả trùng sắp xếp đầy đủ (hòa điểm xếp theo số thứ tự) ở cả 6 cấu hình.

| Cấu hình (500K×768) | Chọn trên card | Chép điểm về + chọn trên CPU |
|---|---:|---:|
| 100% xem, liền nhau | 0,57 ms | 8,8 ms |
| 100% xem, xen kẽ | 1,04 | 15,0 |
| 10% xem, liền nhau | 0,99 | 11,5 |
| 10% xem, xen kẽ | 0,87 | 8,6 |
| 1% xem, liền nhau | 1,89 | 11,2 |
| 1% xem, xen kẽ | 1,07 | 11,0 |

Nhanh ~8-15 lần, chủ yếu nhờ không chép 2 MB điểm về. Sau bước này, chi phí chính của cả truy vấn (xếp hạng ~4 ms hoặc 0,3 ms khi bỏ qua nhóm bị cấm) vượt chi phí chọn top-K. Hạn chế: top-K nằm ở bench, chưa thành thư viện (`synbit/selection.py` đang do phiên khác phụ trách); chưa thử k lớn hay dữ liệu có nhiều điểm hòa.

## Nhiều truy vấn trong một lượt đọc (đo thêm 2026-12-13)
Mã: `bench/multi_query_bench.py` -> `results/multi_query.json`. 500K×768 (586 MB), mỗi luồng một vector và Q bộ cộng dồn; kết quả mọi truy vấn trùng từng bit với NumPy. Trung vị 7 lần, card dùng chung nên Q=1 dao động (3-4,6 ms).

| Số truy vấn Q | Thời gian | Mỗi truy vấn | Nhanh hơn chạy lặp Q lần |
|---:|---:|---:|---:|
| 1 | 4,6 ms | 4,6 ms | 1,0x |
| 2 | 3,9 | 1,95 | 2,4x |
| 4 | 4,3 | 1,09 | 4,3x |
| 8 | 4,4 | 0,55 | 8,5x |
| 16 | 7,1 | 0,44 | 10,5x |

Đến Q=8 thời gian gần như không đổi (vẫn bị giới hạn bởi băng thông đọc vector); từ Q=16 bắt đầu tới giới hạn tính toán. Hạn chế: chưa kết hợp với lọc quyền và chọn top-K cho từng truy vấn; mã nguồn kernel sinh bằng chuỗi cho từng Q; chưa thử Q>16 hay chiều khác.
