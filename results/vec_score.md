# Chấm điểm embedding trên Synbit (đo thử)

Sinh bởi `bench/vec_score_bench.py` (số thô: `results/vec_score.json`). RTX 4070 12 GB (đỉnh băng thông bộ nhớ theo thông số hãng ~504 GB/s), trung vị 7 lần, GPU dùng chung với phiên khác.

Phép đo: tích vô hướng f32 của 1 truy vấn với n vector, mỗi luồng một vector. Kết quả trùng **từng bit** với NumPy (cùng thứ tự cộng, không FMA).

| n vector x chiều | Dữ liệu | Bố cục theo hàng (vector liền nhau) | Bố cục theo cột (cùng chiều liền nhau) |
|---|---:|---:|---:|
| 1M x 64 | 244 MB | 1,75 ms = 146 GB/s | **0,70 ms = 363 GB/s** |
| 1M x 128 | 488 MB | 3,77 ms = 136 GB/s | **1,55 ms = 331 GB/s** |
| 200K x 768 | 586 MB | 5,34 ms = 115 GB/s | **1,49 ms = 414 GB/s** |
| 200K x 1024 | 781 MB | 8,10 ms = 101 GB/s | **2,00 ms = 409 GB/s** |

Dòng 1024 đo ở lần chạy thứ hai (`results/vec_score.json` hiện giữ lần này). Trong lần đó dòng 1M x 128 ra 12,1 / 10,3 ms vì card đang bị phiên khác dùng; bảng giữ số lần đầu cho dòng đó. Dòng 768 và 1024 hai lần gần như nhau.

## Điều rút ra

1. **Gốc của tốc độ là cách xếp dữ liệu, không phải kernel.** Cùng một phép tính, xếp theo cột (các luồng cạnh nhau đọc ô cạnh nhau, tức "gộp" được lần đọc) nhanh hơn xếp theo hàng 2,4-3,6 lần và đạt khoảng 65-82% băng thông đỉnh của card.
2. Synbit không có bộ nhớ chia sẻ hay tensor core, nhưng với phép "mỗi luồng một vector" thì chạm gần trần băng thông. Giới hạn là băng thông bộ nhớ, nên nén (int8, PQ) cho lợi gần tuyến tính: ít byte hơn = nhanh hơn.
3. Với 1 truy vấn, chưa phải nhanh nhất có thể: dữ liệu được đọc lại cho mỗi truy vấn. Gom nhiều truy vấn trong cùng một lượt đọc sẽ chuyển bài toán sang giới hạn tính toán. **Chưa đo.**

## Chưa đo / hạn chế

- Chưa so với cuVS/CAGRA, FAISS, Milvus (không cài trên máy này); CAGRA tìm gần đúng nên không phải quét toàn bộ, so sánh công bằng cần cùng recall.
- Mới quét toàn bộ (brute force), chưa có chỉ mục đồ thị gần đúng; chưa chọn top-K trong kernel; chưa đo nén int8/PQ.
