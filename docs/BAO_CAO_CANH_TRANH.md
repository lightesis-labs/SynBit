# Báo cáo công khai: SynBit cạnh tranh với ai, so với Taichi ra sao

Ngày: 2026-12-14. Báo cáo này tóm tắt; số đo gốc và cách đo nằm ở `docs/PAPER_NOTES.md`, bảng đối thủ ở `docs/DOI_THU.md`, bảng tốc độ ở `docs/BENCHMARKS.md` mục 14.

## 1. SynBit là gì, nói ngắn

Người dùng (hoặc AI) viết phép tính song song bằng một tập con Python. SynBit dịch thành một chương trình dạng byte, rồi chạy giống hệt từng bit trên CPU, card NVIDIA (CUDA) và Vulkan. Có kiểm tra an toàn (vượt mảng, hết lượt lặp) luôn bật. Đầu vào đã hỗ trợ: Python và TypeScript/JavaScript. Go mới chỉ gọi chạy tệp chương trình đã biên dịch. "AI sinh trực tiếp mã lệnh" và các ngôn ngữ khác là định hướng, chưa phải tính năng đã có.

## 2. Đối thủ

| Công cụ | Cạnh tranh ở đâu |
| --- | --- |
| Taichi | Gần nhất: viết bằng Python, chạy CPU/CUDA/Vulkan, có gói biên dịch sẵn theo từng đích |
| NVIDIA Warp | Python cho CPU và GPU NVIDIA, mạnh ở mô phỏng, robot, học máy |
| Slang | Đồ họa và tính toán, nhiều đích, cú pháp riêng |
| Futhark | Phép toán trên mảng, ngôn ngữ riêng, đích GPU OpenCL/CUDA/HIP |
| CUDA viết tay | Nhanh nhất khi đã tối ưu, nhưng không có kiểm tra an toàn mặc định |

Nguồn từng mục: `docs/DOI_THU.md`.

## 3. So với Taichi

**Hơn:**
- Khởi động (lần chạy đầu) nhanh hơn khoảng 2–6 lần (đo 2026-12-14, card đang bận).
- Kết quả số lẻ giống đối chiếu: Taichi lệch ở 2 bài (Mandelbrot, a·x+y) kể cả khi tắt `fast_math`; SynBit lệch 0.
- Một chương trình dạng byte dùng chung cho nhiều đích, có kiểm tra khi nạp.
- Kiểm tra an toàn luôn bật.

**Ngang hoặc thua:**
- Khi dữ liệu đã nằm sẵn trên card: mỗi bên thắng vài bài. Lợi thế "việc nhỏ nhanh hơn 10 lần" của lượt đo 2026-12-13 **không lặp lại được** khi đo lại.
- Taichi trưởng thành hơn, cộng đồng lớn, nhiều tính năng (dữ liệu thưa, đồ họa).
- Model AI đã học Taichi và CUDA nhiều hơn: viết SynBit không có tài liệu vẫn kém (xem `results/llm_compare.md`).

## 4. Hiệu năng (tóm tắt)

- Nhân ma trận f32 (RTX 4070): SynBit ≈ CUDA viết tay không kiểm tra; chia ô qua vùng nhớ dùng chung nhanh 2,9–3,2 lần, 0 ô khác. (`results/matmul_gap.md`)
- Đối đầu 5 bài nhỏ với Taichi, Warp: SynBit dẫn hoặc ngang ở "lần đầu" và "trọn gói"; thua Warp và CUDA viết tay ở "trên card" cho vài bài.
- Mã hoá/băm: SHA-256 1M × 32 byte còn 0,25–0,28 ms; ChaCha20 64 MiB 0,45–0,48 ms.

## 5. Phương pháp luận và điểm yếu

Cách đo: mỗi công cụ một tiến trình, tắt bộ nhớ đệm của driver, trung vị nhiều lần, 3 vòng đổi thứ tự, đối chiếu NumPy, hạt giống 2026. Bài kiểm thử so Python (bản đối chiếu độc lập) với Rust, CPU, CUDA, Vulkan.

Còn yếu, chưa đủ cho bài báo:
- Chỉ một máy; máy dùng chung nên số dao động mạnh (có lúc 2 lần giữa hai lượt).
- Ít bài, do chính tác giả SynBit viết cho cả ba công cụ.
- "Trên card" của SynBit đi qua lớp phiên, Taichi gọi kernel trực tiếp: chưa cùng lượng việc.
- Chưa báo độ phân tán, mới trung vị.
- Chưa đo trên máy khác, hệ điều hành khác, card AMD/Intel.

**Việc cần làm tiếp:** đo lại lúc card rảnh, thêm máy, thêm bài do người ngoài viết, báo khoảng dao động.
