# SynBit là gì, để làm gì, dùng vào đâu

Cập nhật: 2026-12-15.

## Nói trong một câu

**SynBit giúp đưa các phần tính toán lặp lại nhiều lần lên card đồ họa (hoặc chạy trên mọi nhân của CPU), bằng một hàm ngắn viết theo cú pháp Python hoặc TypeScript/JavaScript.**

Python là đầu vào đầu tiên; TypeScript/JavaScript cũng đã viết được hàm tính ([NODE.md](NODE.md)); Go gọi chạy chương trình đã biên dịch sẵn ([GO.md](GO.md)). Cả hai đầu vào chỉ nhận **một tập con** của ngôn ngữ. Các ngôn ngữ khác, và việc AI sinh trực tiếp mã lệnh, là định hướng chưa làm.

## Vấn đề đang giải

Nhiều máy có card đồ họa rất mạnh nhưng ngoài chơi game thì ngồi không, vì sai khiến nó khó: phải học ngôn ngữ riêng, cài bộ công cụ nặng, và mã viết cho hãng này chưa chắc chạy trên hãng khác.

Ví dụ có 4 triệu đơn hàng cần tính lại thuế. Bạn chỉ viết **cách tính cho một đơn**, SynBit chạy song song cho tất cả.

```python
def thue(i: index, gia: u32s) -> u32:
    return gia[i] / 10
```

## Chạy được ở đâu

| Nơi chạy | Đã kiểm chứng đến đâu |
|---|---|
| Card NVIDIA (CUDA) và Vulkan trên Windows, RTX 4070 | Đầy đủ; mọi số đo tốc độ lấy ở đây |
| CPU x86-64, không cần card | Đầy đủ; cài thêm ISPC thì hàm đủ lớn chạy nhanh hơn nhiều |
| Linux trong Docker (WSL2), card NVIDIA | Một phần |
| Linux trên chip ARM 64 bit, chỉ CPU | Một phần: đạt kiểm thử, chưa đo tốc độ |
| Card AMD, Intel, máy Mac, điện thoại | **Chưa thử** |

Chi tiết: [HO_TRO_PHAN_CUNG.md](HO_TRO_PHAN_CUNG.md). Cần Python 3.10 trở lên; chạy trên card không cần cài CUDA Toolkit hay Vulkan SDK.

## Ý nghĩa

1. **Hạ rào cản.** Người biết Python hoặc JavaScript cơ bản cũng dùng được card đồ họa.
2. **Hợp với AI viết mã.** Mỗi phép tính là một hàm ngắn, khuôn chặt; viết sai thì báo lỗi rõ để AI tự sửa. Trên 16 bài khó, AI có đọc tài liệu viết đúng ngay 48/48 lượt, ngang CUDA; không đọc tài liệu thì vẫn kém CUDA ([chi tiết](BENCHMARKS.md)).
3. **Tin được kết quả.** CPU, card NVIDIA và Vulkan cho kết quả giống nhau từng bit; kiểm tra vượt mảng và lặp vô tận luôn bật.
4. **Gửi chương trình rất gọn.** Một chương trình chỉ vài trăm byte; bị hỏng khi gửi thì được phát hiện và không chạy. Đây không phải chữ ký chống giả mạo.

## Có sẵn những gì

- **Phép tính dựng sẵn:** biến đổi, lọc, gộp, cộng dồn, sắp xếp, gom nhóm, ghép bảng, chọn k giá trị lớn nhất, nhân ma trận, lớp mảng gần giống NumPy.
- **Giữ dữ liệu trên card** giữa nhiều bước, khỏi chép qua lại; xử lý từng khúc khi dữ liệu lớn hơn bộ nhớ.
- **Máy chủ** nhận yêu cầu qua mạng, gom nhiều câu hỏi thành một mẻ, nối nhiều phép tính liên tiếp ([WEB.md](WEB.md), [DOCKER.md](DOCKER.md)).
- **Cổng cho trợ lý AI** (`synbit mcp`, [SU_DUNG.md](SU_DUNG.md)).
- **Chia việc cho nhiều card:** đã có cho một số phép ([MULTI_GPU.md](MULTI_GPU.md)).

## Dùng vào đâu

### Đã chạy được và đã đo

| Tình huống | Ví dụ thực tế | Kết quả đo (RTX 4070) |
|---|---|---|
| Tìm kiếm cho trợ lý AI | Trong 500.000 đoạn tài liệu, tìm 10 đoạn gần câu hỏi nhất, chỉ lấy đoạn người hỏi được phép xem | Vài đến vài chục mili giây, NumPy mất 100 đến 800 ([số đo](../results/embedding_pipeline.md)) |
| Tra cứu hàng loạt | 4 triệu lượt tìm trong 16 triệu mã số | Nhanh hơn C++ khoảng 120 lần |
| Vẽ hình, xử lý ảnh | Hình Mandelbrot 4 triệu điểm | Nhanh hơn C++ khoảng 47 lần |
| Máy chủ đông người hỏi | 1024 người hỏi cùng lúc, mỗi câu dò 262.000 số | Phục vụ gấp khoảng 4 lần Node.js ([số đo](../results/net.md)) |
| Học và nghiên cứu | Mô phỏng máy tính lượng tử tới 30 qubit tùy bộ nhớ card | [Số đo](../results/quantum_sim.md) |

Các số này đo trên một máy, phần lớn chưa tính thời gian chép dữ liệu sang card. Đọc [BENCHMARKS.md](BENCHMARKS.md) trước khi trích dẫn.

### Tiềm năng, chưa làm hoặc đang làm

- AI tự viết và chạy công cụ tính toán cho chính nó trong việc thật, với nhiều trợ lý khác nhau.
- AI sinh thẳng mã lệnh (hiện AI mới viết mã dạng chữ).
- Kiểm chứng trên card AMD, Intel và đo tốc độ trên máy ARM.

## Khi nào KHÔNG nên dùng

- Dữ liệu ít hoặc phép tính đơn giản: NumPy nhanh hơn.
- Việc phải làm lần lượt, bước sau chờ bước trước.
- Mỗi lần chỉ chạy một phép nhỏ trên dữ liệu mới: thời gian chép sang card ăn hết phần lợi.
- Huấn luyện mô hình AI lớn: hãy dùng PyTorch hoặc JAX.

## Khác gì công cụ có sẵn

Taichi và NVIDIA Warp cũng cho viết Python chạy trên card, và trưởng thành hơn SynBit nhiều. Điểm riêng của SynBit là bộ lệnh nhỏ được kiểm tra chặt trước khi chạy, kết quả giống nhau từng bit và hướng tới việc AI viết chương trình. Đã đo đối đầu với Taichi, Warp và Numba, có cả bài SynBit thua ([bảng mới nhất](../results/duel_v2.md), [khảo sát](DOI_THU.md)).

SynBit phát hành theo [giấy phép MIT](../LICENSE).
