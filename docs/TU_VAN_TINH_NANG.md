# SynBit còn thiếu gì, và làm sao để thật nhanh

> **Bản tư vấn cũ, giữ làm lịch sử.** Nhiều mục ghi "chưa có" nay đã làm (sắp xếp, lọc, gom nhóm, ghép bảng). Hiện trạng xem [BLOCKS.md](BLOCKS.md) và [TONG_QUAN_KY_THUAT.md](TONG_QUAN_KY_THUAT.md).

Ngày 12/12/2026. Máy: card RTX 4070 (12 GB bộ nhớ, khe PCIe 4.0 x16), hai ổ SSD NVMe
và một ổ cứng quay.

## 1. Hiện viết được gì

Đã thử trực tiếp bằng trình dịch hiện tại:

| Khả năng | Có chưa | Ghi chú |
|---|---|---|
| `if`, `while`, `break`, `continue` | Có | |
| Làm cùng một việc cho mọi phần tử ("map") | Có | Đây là cách chạy gốc: mỗi luồng một phần tử |
| `for ... in range(...)` | Có | Mới thêm ngày 12/12 |
| `min`, `max` (hai số) | Có | Mới thêm ngày 12/12 |
| `abs`, `sqrt`, sin, cos, hàm mũ... | Chưa | |
| Hàm con, gọi hàm | Chưa | |
| Gán nhiều biến, `a if x else b` | Chưa | |
| Danh sách riêng của từng luồng | Chưa | Chỉ có mảng truyền từ ngoài vào, tối đa 8 mảng |
| "map" kiểu từ điển (tra theo khóa) | Chưa | |
| Số nguyên 64 bit | Chưa | Chỉ có số 32 bit |
| Sắp xếp | Chưa có sẵn | Dự án có một bản sắp xếp ghép từ 5 chương trình nhỏ |
| Tính tổng dồn, gộp kết quả | Một phần | Có ở lớp công cụ cho AI, chưa có trong ngôn ngữ |
| Đọc, ghi file | Chưa | |

**Cái bẫy quan trọng nhất:** nhiều luồng cùng cộng vào một ô thì card cho kết quả
sai mà không báo gì. Thử 100.000 luồng, mỗi luồng cộng 1: bộ xử lý ra 100000,
card (cả đường NVIDIA lẫn Vulkan) ra **5**.

## Các cơ chế thuật toán nền tảng (kiểm tra ngày 12/12, 56 bài kiểm tra đạt)

Phần lõi đã chắc: dịch chương trình, chạy trên bộ xử lý và hai đường card, báo lỗi
vượt mảng và lặp quá lâu, ảnh chương trình chịu nhiễu. Bộ thuật toán dùng chung
thì chưa xong:

| Cơ chế | Tình trạng |
|---|---|
| Làm hàng loạt trên mọi phần tử | Xong |
| Gộp (tổng, nhỏ nhất, lớn nhất), tổng dồn | Chỉ có ở lớp công cụ cho AI; tổng dồn làm theo cách tốn việc |
| Sắp xếp | Bản mẫu: chỉ số nguyên không âm, không kèm dữ liệu đi theo, chưa gọi được bằng một lệnh |
| Tìm kiếm | Phải tự viết |
| Lọc, đếm theo nhóm, bảng tra theo khóa | Chưa có |
| Duyệt đồ thị | Viết được; điểm có quá nhiều cạnh phải tự chia khúc ([số đo](../results/graph_fuzzy.md)) |
| Nhiều bước nối nhau | Chạy được, nhưng lớp công cụ kéo dữ liệu về sau mỗi bước |
| Nhiều luồng ghi chung một ô | Sai mà không báo |

Cam kết "bộ xử lý và card ra cùng kết quả" chỉ đúng khi mỗi luồng ghi vào ô riêng.
Trước khi có phép cộng an toàn, nên cho bản chạy đối chiếu phát hiện và cảnh báo
trường hợp nhiều luồng đụng cùng một ô.

## 2. Nên thêm gì, theo thứ tự

**Bậc 1: cần cho tốc độ và độ đúng**

1. Cộng an toàn vào ô dùng chung (phép "atomic"): sửa được cái bẫy ở trên.
2. Cho các luồng trong một nhóm dùng chung bộ nhớ nhanh trên card, chờ nhau và
   trao đổi trực tiếp. Không có ba thứ này thì không viết được sắp xếp hay gộp
   kết quả ở tốc độ hàng đầu.
3. Bộ phép có sẵn do người viết kỹ một lần: sắp xếp, tìm kiếm, lọc, gộp, tổng
   dồn, đếm theo nhóm, bảng tra theo khóa. AI chỉ gọi tên, không tự viết lại.
4. Giữ dữ liệu trên card giữa các bước, gửi cả chuỗi bước trong một lần.

**Bậc 2: cho dễ viết**

`abs`, hàm toán, hàm con (chèn thẳng vào chỗ gọi), mảng nhỏ riêng của từng luồng,
số 64 bit và 16 bit (`for`, `min`, `max` đã có).

**Không nên thêm:** danh sách co giãn, chuỗi chữ, đối tượng, đệ quy. Chúng chạy
rất kém trên card.

Thêm lệnh mới phải nâng phiên bản định dạng ảnh chương trình. Chương trình cũ vẫn
phải chạy được (quy tắc trong AGENTS.md).

## 3. Về mục tiêu "nhanh hàng đầu thế giới"

Hiện **chưa đạt**. SynBit ngang với bản viết tay trong dự án, nhưng bản viết tay
đó cũng chỉ là bản đơn giản.

- Sắp xếp 16 triệu số hiện mất khoảng 40 ms, tức khoảng 0,4 tỷ số mỗi giây.
- Cách sắp xếp tốt nhất được công bố (Onesweep) đạt 29,4 tỷ số mỗi giây trên card
  máy chủ A100 ([bài báo](https://arxiv.org/abs/2206.01784)). A100 mạnh hơn RTX
  4070 nhiều, nên trên máy này mức thực tế thấp hơn. Ước đoán vẫn còn cách khoảng
  10 lần trở lên; cần đo thư viện của NVIDIA trên chính card này để biết chắc.

Cách làm hợp lý: với mỗi bài (sắp xếp, tìm kiếm, gộp...) đặt **mốc so sánh là thư
viện mạnh nhất hiện có** chạy trên cùng máy, chỉ nói "hàng đầu" khi đo được.

## 4. Đọc ghi file, truy cập ngẫu nhiên

Card không tự đọc ổ đĩa được trên máy này. Đường đọc là ổ SSD → bộ nhớ máy → card.

| Nơi để dữ liệu | Tốc độ cỡ | Ghi chú |
|---|---|---|
| Bộ nhớ trên card | khoảng 500 GB/giây | 12 GB |
| Đường từ máy sang card | khoảng 25 GB/giây | |
| SSD NVMe | 3,5 đến 7 GB/giây khi đọc liền mạch | ổ chứa dự án là loại chậm hơn trong hai ổ |
| Ổ cứng quay | đọc ngẫu nhiên chỉ cỡ trăm lần mỗi giây | đừng để dữ liệu ở đây |

(Các con số trong bảng là thông số cỡ chung, chưa đo trên máy này.)

Hướng làm cực đoan mà vẫn thực tế, theo thứ tự lợi ích:

1. **Bỏ việc đóng gói dữ liệu thành chữ khi gọi từ Python.** Đây là chỗ chậm lớn
   nhất đã đo: tìm 1 triệu lượt mất 721 ms, khi giữ dữ liệu trên card chỉ 25 ms.
2. **Dữ liệu vừa bộ nhớ thì nạp một lần rồi giữ đó.** Truy cập ngẫu nhiên lúc đó
   không còn đụng ổ đĩa.
3. **Dữ liệu lớn hơn bộ nhớ: gom yêu cầu.** Card tính ra hàng nghìn vị trí cần
   đọc, chương trình chủ xếp thứ tự, gộp các vị trí gần nhau, đọc song song, chép
   thẳng vào vùng nhớ mà card lấy được, rồi card tính tiếp.
4. **Nén trên ổ, giải nén bằng card** khi đọc khối lớn (Windows có
   [DirectStorage](https://devblogs.microsoft.com/directx/directstorage-1-1-now-available/)).
   Lợi cho đọc khối lớn; chưa thấy bằng chứng lợi cho đọc lẻ ngẫu nhiên.
5. **Cho card đọc thẳng ổ đĩa** (GPUDirect Storage của NVIDIA): tài liệu hướng về
   Linux và máy chủ, tôi không tìm thấy xác nhận hỗ trợ Windows hay card chơi
   game ([tài liệu](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html)).
   Chưa nên theo.

## 5. Nhiều chương trình cùng lúc: làm sao chạy sớm nhất (đo ngày 12/12)

Đo trên máy này (RTX 4070) với các chương trình nhỏ, mỗi cái một khác, không cho
trình điều khiển card dùng lại kết quả cũ. Cách đo: `bench/launch_latency.py`.

**Một chương trình mất thời gian ở đâu**

| Bước | Thời gian |
|---|---:|
| Đọc ảnh thành chương trình | 0,13 ms |
| SynBit đổi sang mã của card | 0,03 ms |
| **Trình điều khiển card dịch tiếp** | **8,5 ms** |
| Bấm chạy | khoảng 0,02 ms |

Ảnh không phải chỗ chậm. Chỗ chậm là bước card dịch.

**Cả loạt chương trình phải chờ bao lâu**

| Cách | 64 cái | 256 cái |
|---|---:|---:|
| Dịch lần lượt (cách hiện có) | 0,50 giây | 3,2 giây |
| Chia 16 luồng trong một tiến trình | 0,48 giây | 3,2 giây |
| Gộp tất cả vào một gói rồi dịch | 0,27 giây | 1,6 giây |
| 8 tiến trình phụ dịch song song | 0,10 giây | 0,4 đến 0,5 giây |
| Không dịch: chạy kiểu thông dịch, bấm từng cái | 0,015 giây | 0,063 giây |
| Không dịch: một lần bấm chạy cả loạt (bản thử) | 0,0005 giây | 0,0015 giây |

Bốn dòng đầu chỉ tính thời gian dịch (chạy thêm vài ms). Hai dòng cuối tính cả
chạy, mỗi chương trình 4.096 luồng. "Thông dịch" là một đoạn mã cố định trên card
đọc từng lệnh của chương trình, nên không phải dịch gì cho chương trình mới.

**Cái giá của thông dịch: chạy chậm hơn**

| Việc | Đã dịch | Thông dịch |
|---|---:|---:|
| Việc nhỏ, 4.096 luồng | 0,08 ms | 0,11 ms |
| Cùng việc, 1 triệu luồng | 0,14 ms | 1,0 đến 1,5 ms |
| Việc nặng nhiều vòng lặp (đặt 15 quân hậu) | 0,054 giây | 20,6 giây |

**Hướng nên làm**

1. **Một chương trình thường trực giữ card.** Mở card mất khoảng 60 ms, dựng bộ
   thông dịch mất 0,1 đến 0,3 giây; chỉ trả một lần lúc khởi động.
2. **Việc nhỏ: gom cả loạt, thông dịch, một lần bấm chạy.** Đây là "nhận là chạy".
3. **Việc nặng hoặc dùng lại nhiều: giao tiến trình phụ dịch.** Dịch xong chỉ cần
   0,06 ms để nạp. Mỗi tiến trình phụ chiếm thêm khoảng 135 MB bộ nhớ card (8 cái
   khoảng 1,1 GB).
4. **AI viết con số thành đầu vào, đừng viết cứng trong chương trình.** Các chương
   trình chỉ khác con số sẽ thành một chương trình, dịch một lần. Làm được ngay.
5. **Đưa chương trình chạy thẳng, lưu ảnh sau** nếu AI không bắt buộc xuất ra ảnh.

**Chỗ còn vướng**

- Cách "một lần bấm chạy cả loạt" mới là bản thử trong tập đo: mọi chương trình
  chung dữ liệu vào và cùng số luồng. Chưa thử trong loạt có chương trình lỗi hoặc
  chạy mãi.
- Một chương trình chạy quá lâu sẽ giữ kết quả của cả loạt. Windows còn có thể
  ngắt card nếu một lần chạy kéo dài vài giây.
- Không đổi giữa chừng từ thông dịch sang bản đã dịch được. Cần đoán trước việc
  nào nặng, hoặc cho chạy thử với giới hạn vòng lặp thấp rồi chạy lại. Chạy lại
  chỉ an toàn khi giữ nguyên được dữ liệu ban đầu.
- Mới đo trên đường NVIDIA. Đường Vulkan (card hãng khác) chưa đo.

## 6. Đề xuất bước tiếp theo

Làm "cộng an toàn + nhóm dùng chung bộ nhớ" rồi viết lại sắp xếp, đo với thư viện
NVIDIA. Đó là phép thử trả lời được câu "SynBit có thể nhanh hàng đầu không".
