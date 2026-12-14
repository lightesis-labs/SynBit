# So với Redis (tìm vector) — đi nhiều bước trên quan hệ mờ (2026-12-13)

> **Tài liệu lịch sử.** Phần này đã tách thành dự án riêng ([SynGraph](https://github.com/lightesis-labs/SynGraph)); mã đo nêu bên dưới không còn trong kho này.

Mã đo: `bench/redis_bench.py` → `results/redis.json`.
Lệnh: `OPENBLAS_NUM_THREADS=6 python bench/redis_bench.py 20000` (cần Docker và `pip install redis`).
Dữ liệu: 20.000 bản ghi × 3 vector 1024 chiều (nhân tạo, seed 7), 100 câu hỏi, mỗi câu 3 điểm xuất phát, đi 2 bước, 4 quan hệ, ngưỡng 0,7, mỗi đỉnh lấy tối đa 4 láng giềng.
Máy: i5-13600K, RTX 4070, Windows 11, Docker Desktop (WSL2). Redis 8 (anh chính thức `redis:8`, bộ tìm kiếm có sẵn), chỉ số FLAT (chính xác) và HNSW (M=16, EF_CONSTRUCTION=200, EF_RUNTIME=100), cosine.

Redis không có phép "đi nhiều bước", nên bước đi được viết ở phía khách: mỗi lần mở rộng một đỉnh là một lần gọi KNN (đúng hàm đi của FuzzyGraph, chỉ đổi nguồn láng giềng). Mỗi câu hỏi tốn 24 lần gọi.

| | Một câu hỏi đi 2 bước | Ghi chú |
|---|---|---|
| FuzzyGraph, đọc bảng tính sẵn | **0,12 ms** | dựng bảng 9,9 s một lần (CPU) |
| FuzzyGraph, quét sống CPU | ~113–125 ms | (từ phép đo khác, chạy khác lúc) |
| Redis HNSW — riêng thời gian máy chủ | 29 ms | 1,2 ms mỗi lần gọi × 24 |
| Redis HNSW — đo đầu-cuối qua Docker | 155 ms | mỗi lần gọi qua Docker Desktop mất thêm ~6 ms |
| Redis FLAT — riêng thời gian máy chủ | 173 ms | 7,2 ms mỗi lần gọi × 24 |
| Redis FLAT — đo đầu-cuối | 353 ms | |

Cả ba đường cho cùng tập kết quả với quét thẳng NumPy: 100/100 câu (kể cả HNSW).
Nạp dữ liệu (20k bản ghi): Redis 13–26 s; chỉ số HNSW dựng thêm 29 s, FLAT ~1 s. Bộ nhớ Redis ~640–660 MB.

## Đọc kết quả cho đúng
- Con số nên so là cột "riêng thời gian máy chủ": mạng Docker Desktop trên Windows tốn ~6 ms mỗi lần gọi, làm Redis trông tệ hơn thực tế. Trên máy chủ Linux thật, đầu-cuối sẽ gần cột máy chủ.
- FuzzyGraph nhanh ~240 lần so với Redis HNSW (máy chủ) vì **đã tính sẵn quan hệ**; Redis phải tìm lại ở mỗi bước. Đổi lại FuzzyGraph tốn thời gian dựng bảng và phải cập nhật khi ghi (đã đo ở `results/updates.md`); Redis ghi vào là dùng được ngay.
- Phép so này nghiêng về kiểu truy vấn "đi nhiều bước qua quan hệ cố định". Với một câu tìm giống nhau đơn lẻ, Redis HNSW (1,2 ms/lần) nhanh hơn quét CPU của FuzzyGraph; đường card của FuzzyGraph (~1 ms) tương đương.
- Redis tìm xấp xỉ (HNSW) có thể bỏ sót; trong phép đo này không bỏ sót, nhưng chưa đo tỉ lệ bỏ sót ở quy mô lớn hơn.
- Chưa đo: 100 nghìn bản ghi trở lên, lọc theo quyền/thẻ, nhiều khách cùng lúc, Redis chạy native trên Linux.
