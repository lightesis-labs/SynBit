# Đường chạy embedding gộp (nhiều truy vấn + quyền + độ mới + top-K)

Mã: `synbit/embedding.py` (`EmbeddingIndex`). Kiểm tra: `tests/test_embedding.py` (7 test). Đo: `.venv\Scripts\python -m bench.embedding_bench` -> `results/embedding_pipeline.json`.

```python
from synbit.cuda import Gpu
from synbit.embedding import EmbeddingIndex

index = EmbeddingIndex(Gpu(), vectors, timestamps, groups, max_queries=16)
results = index.search(queries, allowed, now, decay, weight, k=10)  # [(ids, điểm), ...]
index.close()
```

## Một lần tìm làm gì
1. Một kernel đọc vector một lần, chấm cho cả Q truy vấn: tích vô hướng + `weight / (1 + (now - ts) * decay)`. Vector thuộc nhóm không được xem bị bỏ qua trước khi đọc.
2. Trên card: lấy max mỗi khối 64 điểm. Trên máy: ngưỡng = max khối lớn thứ k; bỏ khối bị chặn hết.
3. Chỉ chép về các khối có max ≥ ngưỡng rồi sắp xếp (hòa điểm: số thứ tự nhỏ trước). Kết quả chính xác, không gần đúng. Nếu quá 256 khối (nhiều điểm hòa) hoặc k lớn hơn số khối thì chép cả hàng điểm (chậm hơn nhưng vẫn đúng).

Điểm trùng từng bit với đường chuẩn NumPy `reference_scores` (kiểm trong test).

## Số đo
RTX 4070, driver 610.88, seed 11, 500.000 vector × 768 chiều, 1000 nhóm quyền, k = 10, trung vị 7 lần (NumPy 3 lần). "Liền" = vector cùng nhóm nằm cạnh nhau. Thời gian tính cả chép kết quả về. NumPy dùng BLAS tính hết rồi che.

| Được xem | Nhóm | GPU Q=1 | GPU Q=8 | GPU Q=16 | NumPy Q=1 | NumPy Q=16 |
|---|---|---:|---:|---:|---:|---:|
| 100% | liền | 7,0 ms | 14,4 ms | 15,1 ms | 113 ms | 509 ms |
| 100% | xen kẽ | 6,0 | 10,0 | 15,8 | 131 | 399 |
| 10% | liền | 7,9 | 14,4 | 31,0 | 151 | 489 |
| 10% | xen kẽ | 33,1* | 7,1 | 22,0 | 111 | 694 |
| 1% | liền | 2,1 | 6,1 | 30,0 | 103 | 562 |
| 1% | xen kẽ | 8,5 | 25,0 | 12,9 | 122 | 792 |

Top-10 trùng NumPy 100% ở mọi cấu hình.

## Đọc số này thế nào
- **Số rất nhiễu** vì card đang được phiên khác dùng chung: cùng một cấu hình giữa hai lần chạy chênh tới vài lần (\* là ví dụ rõ nhất: Q=1 lâu hơn Q=8). Chỉ tin cỡ độ lớn: GPU vài đến vài chục ms cho cả lô, NumPy 100-800 ms. Cần đo lại khi card rảnh trước khi đưa vào bài báo.
- So GPU với CPU, **chưa** so với FAISS-GPU/cuVS, nên không kết luận gì về "hơn thị trường".

## Hạn chế
- Chỉ CUDA (chưa có đường Vulkan). Toàn bộ vector phải nằm trong bộ nhớ card, chưa nén.
- Dữ liệu ngẫu nhiên nhân tạo, một seed. Chưa đo k lớn.
- Chỉ thêm được dữ liệu bằng cách dựng lại chỉ mục.
