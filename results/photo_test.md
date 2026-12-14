# In rồi chụp: ảnh chương trình Synbit so với mã QR

Mục đích: tìm xem tính năng sửa lỗi của ảnh chương trình có ích thật khi chương trình đi qua giấy in và camera hay không. Đây là tình huống có lỗi thật mà lớp kiểm tra thông thường không tự xử lý.

## Cách làm

- Tờ thử: `bench/photo_sheet.py` -> [sheet.pdf](photo/sheet.pdf) (in A4 ở 100%, không "vừa trang") và [sheet.png](photo/sheet.png). Tờ có 5 hàng, mỗi hàng là một chương trình. Bên trái là ảnh Synbit có khung đen, bên phải là mã QR chứa cùng dãy từ. Mã QR dùng chế độ số và mức sửa lỗi M. Cạnh mỗi ô lần lượt là 1,02 / 0,59 / 0,42 / 0,30 / 0,25 mm. Chi tiết nằm ở `photo/sheet.json`.
- Đọc: `bench/photo_read.py ảnh.jpg ...`. Bộ đọc tìm khung, nắn phối cảnh và lấy độ tối giữa từng ô, rồi dùng `synbit.reader.read` để sửa theo độ tin cậy. Mã QR được đọc bằng OpenCV `QRCodeDetector` và `QRCodeDetectorAruco`. Mỗi ảnh ghi thêm một dòng vào `photo/read.json`.
- Kiểm tra: `tests/test_photo.py` (ảnh nghiêng, mờ, lộn ngược, ảnh trống).
- Phần mềm: OpenCV 5.1.0, qrcode, Python 3.14.5, NumPy 2.5.5, chạy trên CPU (i5-13600K).

## Kết quả ảnh chụp giả lập (chưa phải ảnh thật)

Lệnh `bench/photo_read.py --simulate 7`, rồi `8`, rồi `9`. Ảnh giả lập thu cả tờ A4 về chiều rộng 4000, 3000 và 2000 điểm. Sau đó ảnh bị nghiêng phối cảnh tối đa 6%, làm mờ Gauss 1 điểm, chiếu sáng lệch 25–50%, thêm nhiễu 6/255 và nén JPEG chất lượng 85.

| Cạnh ô | Ảnh rộng 4000 | 3000 | 2000 |
| --- | --- | --- | --- |
| 1,02 / 0,59 / 0,42 mm | Cả hai đều đọc đúng 3/3 lần | Cả hai 3/3 | Cả hai 3/3 |
| 0,30 mm | Cả hai 3/3 | Cả hai 3/3 | Synbit 1/3, QR 0/3 |
| 0,25 mm | Synbit 3/3, QR 2/3 | Synbit 3/3, QR 2/3 | Cả hai 0/3 |

- Tổng 45 lần mỗi loại: Synbit đọc đúng 40, QR đọc đúng 37 (bảng trên và số này là của bộ đọc trước khi thêm bước nắn cạnh cong; sau khi thêm, chạy lại cùng lệnh được Synbit 42/45, QR vẫn 37/45). Có 3 lần Synbit đọc được mà QR không đọc được, chưa lần nào ngược lại.
- Không lần nào đọc ra chương trình sai. Khi không đọc được, bộ đọc báo là không đọc được.
- Ở 2000 điểm, cạnh 0,30 mm chỉ còn khoảng 2,9 điểm ảnh mỗi ô, nên đó là giới hạn của cả hai cách.
- Mỗi ảnh mất khoảng 10–36 giây vì bộ đọc thử nhiều khung và nhiều chiều xoay. Bộ đọc chưa được tối ưu.

## Điều phải nói rõ khi trích

- **So sánh chưa công bằng hoàn toàn.** Bộ đọc Synbit biết trước bố cục khung và cỡ lưới. Bộ đọc QR là loại tổng quát. QR còn có bộ đọc mạnh hơn như ZXing, zbar và ứng dụng điện thoại.
- **Ảnh Synbit luôn đệm đủ 64 từ.** Với chương trình nhỏ (27–36 từ), mã QR nhỏ hơn 30–40% diện tích. Với 55–59 từ thì hai bên gần bằng nhau, xem số mm² trong `photo/sheet.json`.
- **Chưa có ảnh chụp thật.** Cần in tờ thử rồi chụp bằng điện thoại để kiểm chứng.

## Ảnh chụp thật

Chưa có. Cách làm: in [sheet.pdf](photo/sheet.pdf) ở 100%, chụp cả tờ ở vài khoảng cách và góc nghiêng, chép **tệp gốc** (không dán vào khung chat, vì chat có thể thu nhỏ ảnh làm sai phép đo) vào thư mục `results/photo/anh_that/`, rồi chạy `.venv\Scripts\python bench\photo_read.py results\photo\anh_that`.

Bộ đọc nhận JPG, PNG, WEBP và HEIC của iPhone (HEIC cần `pip install pillow-heif`, đã cài trong `.venv`; `tests/test_photo.py` kiểm bằng một tệp HEIC tạo ra). Kiểm tra thêm ảnh giả lập rộng 5000 và 6500 điểm (cỡ ảnh 24–48 triệu điểm của điện thoại): Synbit đọc đúng 5/5 hàng, QR 5/5 hàng, nhưng mỗi ảnh mất 47–84 s (chủ yếu do tìm mã QR trên ảnh lớn), thử trên i5-13600K.

## Ảnh giả lập KHÓ (thay cho ảnh thật khi chưa có)

Lệnh: `bench/photo_read.py --hard 7` (rồi `8`, `9`) và `bench/photo_hard_sweep.py` (ghi `photo/hard_sweep.json`). Ngoài các hiệu ứng ở trên, mô hình `simulate_hard` thêm: mực in loang 1 điểm in (600 dpi) mỗi cạnh, ống kính méo thùng 6%, rung tay theo một hướng (khoảng 5 điểm ở ảnh rộng 4000), bóng đổ chéo cộng một vệt tối, hạt giấy, JPEG chất lượng 70. Đây là mô hình đơn giản do tôi tự đặt, **không thay được ảnh thật**. Mỗi cấu hình 45 lượt mỗi loại (3 hạt giống × 3 độ rộng × 5 hàng), i5-13600K, OpenCV 5.1.0.

| Cấu hình | Synbit đúng | QR đúng | Đọc sai |
|---|---|---|---|
| Khó đủ (méo 6%) | 25/45 | 27/45 | 0 |
| Chỉ bỏ méo xuống 2% | 33/45 | 26/45 | 0 |
| Không méo | 35/45 | 24/45 | 0 |
| Chỉ méo 6% (không hiệu ứng khác) | 34/45 | 33/45 | 0 |

- **Phát hiện (kết quả xấu cho Synbit):** méo thùng 6% làm Synbit mất gần hết hàng có ô to nhất (mandelbrot đúng 1/9 ở cấu hình khó đủ, 3/9 khi chỉ có méo; ở các cấu hình méo thấp thì 9/9). QR không bị ảnh hưởng. Nguyên nhân: bộ đọc nắn phối cảnh theo 4 góc khung, mà méo ống kính làm cạnh cong nên lưới ô bên trong lệch quá một ô. Chẩn đoán trực tiếp trên `photo/hard_4000.jpg`: khung đúng nhưng kiểm tra CRC báo sai.
- Méo 2% thì không còn vấn đề. Điện thoại thường tự sửa méo trong phần mềm máy ảnh, nên méo 6% có lẽ là quá khắt khe, nhưng cần ảnh thật mới biết.
- Với ô nhỏ (0,25–0,30 mm) cả hai gần như không đọc được ở cả 3 độ rộng; QR hỏng trước (prefix 0/45 khi khó đủ).
Bảng trên là bộ đọc cũ (nắn 4 góc), lưu ở `photo/hard_sweep_truoc_sua.json`.

### Sau khi sửa: nắn cạnh cong

Cách sửa (`_straighten` trong `bench/photo_read.py`): khi đọc theo 4 góc bị hỏng (CRC sai), đo vị trí thật của 4 cạnh trong của khung ở 15 chỗ mỗi cạnh, rồi nội suy độ lệch vào giữa để nắn lại lưới và đọc lần nữa. Không dùng mô hình méo cụ thể nào, nên áp dụng được cho mọi kiểu cong trơn. Bước này chỉ chạy khi đọc thường thất bại, nên ảnh đang đọc tốt không bị ảnh hưởng. `tests/test_photo.py` kiểm: ảnh méo 8% đọc đúng, và khi tắt bước nắn thì đọc hỏng.

| Cấu hình | Synbit trước | Synbit sau | QR | Đọc sai |
|---|---|---|---|---|
| Khó đủ (méo 6%) | 25/45 | **34/45** | 27/45 | 0 |
| Méo 2% | 33/45 | 35/45 | 26/45 | 0 |
| Không méo | 35/45 | 35/45 | 24/45 | 0 |
| Chỉ méo 6% | 34/45 | **40/45** | 33/45 | 0 |

Hàng ô to nhất đọc đúng 9/9 ở mọi cấu hình. Số mới ở `photo/hard_sweep.json`. Chỗ còn hỏng: ô rất nhỏ (0,25–0,30 mm) ở ảnh rộng 3000 điểm trở xuống, nơi cả hai cách đều hỏng. Ảnh thật vẫn chưa có.
