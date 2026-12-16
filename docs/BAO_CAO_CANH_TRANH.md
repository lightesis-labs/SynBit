# Báo cáo công khai: SynBit cạnh tranh với ai, so với Taichi ra sao

Ngày: 2026-12-14. Báo cáo này tóm tắt; số đo gốc và cách đo nằm ở `docs/PAPER_NOTES.md`, bảng đối thủ ở `docs/DOI_THU.md`, bảng tốc độ ở `docs/BENCHMARKS.md` mục 14.

## 1. SynBit là gì, nói ngắn

Người dùng (hoặc AI) viết phép tính song song bằng một tập con Python hoặc TypeScript/JavaScript. SynBit dịch thành một chương trình dạng byte, rồi chạy giống hệt từng bit trên CPU, card NVIDIA (CUDA) và Vulkan; kiểm tra an toàn luôn bật. Có sẵn các phép lọc, gộp, sắp xếp, ghép bảng, nhân ma trận, giữ dữ liệu trên card, máy chủ nhận yêu cầu qua mạng và cổng cho trợ lý AI. Đã thử đầy đủ trên Windows với RTX 4070 và CPU; Linux (Docker, chip ARM) mới thử một phần; card AMD/Intel và máy Mac chưa thử. Mã nguồn công khai, giấy phép MIT.

Bản giới thiệu đầy đủ: `docs/GIOI_THIEU.md`.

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
- Khởi động (lần chạy đầu) nhanh hơn khoảng 2–7 lần (đo 2026-12-15, máy rảnh, `results/duel_v2.md`).
- Trọn gói (đưa dữ liệu vào, lấy kết quả ra) nhanh hơn ở cả 5 bài.
- Kết quả số lẻ giống đối chiếu: SynBit lệch 0; Taichi (kể cả khi tắt `fast_math`) và Warp lệch ở các bài có số lẻ.
- Một chương trình dạng byte dùng chung cho nhiều đích, có kiểm tra khi nạp.
- Kiểm tra an toàn luôn bật.

**Ngang hoặc thua:**
- Khi dữ liệu đã nằm sẵn trên card (so cùng lượng việc): SynBit hơn Taichi ở a·x+y (khoảng 4 lần) và việc nhỏ (4 lần), ngang ở tìm kiếm, chậm hơn chút ở Mandelbrot. Warp và CUDA viết tay còn nhanh hơn SynBit ở Mandelbrot và việc nhỏ.
- Con số "việc nhỏ nhanh hơn 10 lần" của lượt đo 2026-12-13 không đúng khi đo lại.
- Taichi trưởng thành hơn, cộng đồng lớn, nhiều tính năng (dữ liệu thưa, đồ họa).
- Model AI đã học Taichi và CUDA nhiều hơn: viết SynBit không có tài liệu vẫn kém (xem `results/llm_compare.md`).

## 4. Hiệu năng (tóm tắt)

- Nhân ma trận f32 (RTX 4070): SynBit ≈ CUDA viết tay không kiểm tra; chia ô qua vùng nhớ dùng chung nhanh 2,9–3,2 lần, 0 ô khác. (`results/matmul_gap.md`)
- Đối đầu 5 bài nhỏ với Taichi, Warp: SynBit dẫn hoặc ngang ở "lần đầu" và "trọn gói"; thua Warp và CUDA viết tay ở "trên card" cho vài bài.
- Mã hoá/băm: SHA-256 1M × 32 byte còn 0,25–0,28 ms; ChaCha20 64 MiB 0,45–0,48 ms.

## 5. Phương pháp luận và điểm yếu

Cách đo: mỗi công cụ một tiến trình, tắt bộ nhớ đệm của driver, 5 vòng đổi thứ tự, ghi trung vị kèm khoảng thấp–cao, chỉ chạy khi máy rảnh, đối chiếu NumPy, hạt giống 2026. Bài kiểm thử so Python (bản đối chiếu độc lập) với Rust, CPU, CUDA, Vulkan.

Còn yếu, chưa đủ cho bài báo:
- Chỉ một máy; chưa đo trên hệ điều hành khác, card AMD/Intel.
- Ít bài, do chính tác giả SynBit viết cho cả ba công cụ.
- Chỉ kiểm tra máy rảnh trước mỗi lượt, không phát hiện được tải xen vào giữa chừng.

**Việc cần làm tiếp:** thêm máy, thêm bài do người ngoài viết.
