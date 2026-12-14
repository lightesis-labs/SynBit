# SynBit là gì, để làm gì, dùng vào đâu

## Nói trong một câu

**SynBit là trình biên dịch và hệ thực thi giúp đưa các phần tính toán có thể làm song song lên GPU.**

Hiện SynBit nhận các hàm viết bằng một tập con của Python (đầu vào đầu tiên) hoặc của TypeScript/JavaScript ([NODE.md](NODE.md)). Về lâu dài, các ngôn ngữ khác có thể có bộ chuyển đổi riêng để đưa phần tính toán phù hợp về cùng dạng lệnh SynBit. Một hướng khác là để AI sinh trực tiếp mã lệnh để hệ thực thi SynBit chạy trên GPU.

## Vấn đề đang giải

Máy tính của nhiều người có card đồ họa rất mạnh, nhưng ngoài chơi game thì nó thường ngồi chơi. Lý do là sai khiến nó khó: phải học một ngôn ngữ riêng, cài bộ công cụ nặng, và code viết cho hãng card này chưa chắc chạy trên hãng khác.

Ví dụ bạn có 4 triệu đơn hàng, mỗi đơn cần tính lại thuế. Với SynBit, bạn viết **cách tính cho một đơn**, rồi GPU chia các đơn hàng ra xử lý song song. Ứng dụng chính vẫn đảm nhiệm việc đọc dữ liệu, gọi phép tính và sử dụng kết quả.

```python
def thue(i: index, gia: u32s) -> u32:
    return gia[i] / 10
```

## Ý nghĩa

1. **Hạ rào cản.** Người biết Python cơ bản cũng dùng được card đồ họa.
2. **Hợp với AI viết code.** Mỗi phép tính là một hàm ngắn, có khuôn chặt. Viết sai thì bị báo lỗi rõ ràng, AI đọc lỗi và tự sửa. Thử với 16 bài: Claude Sonnet 5.5 có đọc tài liệu viết đúng ngay cả 16 bài. Trên 16 bài khó, sau khi sửa các chỗ AI hay vấp, có đọc tài liệu thì đúng ngay 48/48, ngang CUDA; không đọc tài liệu thì vẫn kém CUDA ([chi tiết](BENCHMARKS.md)).
3. **Tin được kết quả.** Cùng chương trình chạy trên CPU, card NVIDIA hay Vulkan cho ra kết quả giống nhau từng bit, nên kiểm tra được AI (hay người) làm đúng chưa.
4. **Gửi chương trình rất gọn.** Một chương trình chỉ vài trăm byte; bị hỏng khi gửi thì được phát hiện, không chạy sai âm thầm.

## Dùng vào đâu

### Đã chạy được và đã đo

| Tình huống | Ví dụ thực tế | Kết quả đo (RTX 4070, so với CPU) |
|---|---|---|
| **Tìm kiếm cho trợ lý AI** | Trong 500.000 đoạn tài liệu, tìm 10 đoạn gần câu hỏi nhất, chỉ lấy đoạn người hỏi được phép xem, ưu tiên bài mới | Khoảng vài đến vài chục mili giây, NumPy mất 100 đến 800 ([số đo](../results/embedding_pipeline.md)) |
| **Tra cứu hàng loạt** | 4 triệu lượt tìm trong 16 triệu mã số | Nhanh hơn C++ khoảng 120 lần |
| **Vẽ hình, xử lý ảnh** | Vẽ hình Mandelbrot 4 triệu điểm | Nhanh hơn C++ khoảng 47 lần |
| **Máy chủ đông người hỏi** | 1024 người hỏi cùng lúc, mỗi câu phải dò 262.000 số; máy chủ gom lại thành một mẻ | Phục vụ gấp khoảng 4 lần Node.js ([số đo](../results/net.md)) |
| **Học và nghiên cứu** | Mô phỏng máy tính lượng tử trên máy cá nhân, tới 30 qubit tùy bộ nhớ card | [Số đo](../results/quantum_sim.md) |

Các số này đo trên một máy, phần lớn chưa tính thời gian chép dữ liệu sang card. Xem [BENCHMARKS.md](BENCHMARKS.md) trước khi trích dẫn.

### Tiềm năng, chưa làm hoặc đang làm

- **AI tự viết và chạy công cụ tính toán cho chính nó.** Người dùng hỏi "lọc và cộng doanh thu 10 triệu dòng", AI viết một hàm nhỏ, chạy trên card, trả lời. Đã có phiên làm việc cho AI và cổng cắm vào trợ lý AI (`synbit mcp`, xem [SU_DUNG.md](SU_DUNG.md)); phần còn lại là thử với nhiều trợ lý và nhiều việc thật.
- **AI sinh thẳng mã lệnh.** Đích xa: mô hình AI sinh ra trực tiếp chuỗi lệnh SynBit và GPU chạy ngay. Hiện AI mới viết code dạng chữ.
- **Chia việc cho nhiều card.** Đã có cho một số phép, chưa phải tất cả ([MULTI_GPU.md](MULTI_GPU.md)).
- **Card AMD, Intel và máy Mac.** Chưa được kiểm chứng.

## Khi nào KHÔNG nên dùng

- Dữ liệu ít hoặc phép tính đơn giản: NumPy nhanh hơn.
- Việc phải làm lần lượt, bước sau chờ bước trước.
- Mỗi lần chỉ chạy một phép nhỏ trên dữ liệu mới: thời gian chép sang card ăn hết phần lợi.
- Huấn luyện mô hình AI lớn: hãy dùng PyTorch hoặc JAX.

## Khác gì công cụ có sẵn

Taichi và NVIDIA Warp cũng cho viết Python chạy trên card, và chín hơn SynBit nhiều. Điểm riêng của SynBit là bộ lệnh nhỏ được kiểm tra chặt trước khi chạy, kết quả giống nhau từng bit và hướng tới việc AI viết chương trình. Đã đo đối đầu với Taichi, Warp và Numba, có cả bài SynBit thua ([số đo](BENCHMARKS.md#14-so-đối-đầu-với-taichi-warp-numba), [khảo sát](DOI_THU.md)).
