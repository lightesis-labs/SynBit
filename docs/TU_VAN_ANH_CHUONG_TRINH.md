# Ảnh chương trình: chống lỗi và cho model tự sinh song song (12/12)

> **Đã lỗi thời (13/12/2026):** cơ chế ảnh chương trình đã được bỏ. Giữ lại làm lịch sử; mã đo nêu bên dưới không còn trong kho.

## 1. Ảnh hiện tại chịu được gì

Ảnh hiện tại: mỗi điểm là một bit. Sửa được mảng hỏng tới 8×8 điểm, hỏng nhiều hơn
thì từ chối chạy.

Đo trên một chương trình thử (bài vẽ Mandelbrot, ảnh 64×39), 500 lần mỗi ô. Số là
tỷ lệ đọc lại **đúng y hệt**. Cách đo: `bench/image_noise.py`.

| Kiểu làm hỏng | Đang dùng | Đọc theo độ xám | Phóng 4 lần | Phóng 8 lần |
|---|---:|---:|---:|---:|
| Lật ngẫu nhiên 0,3% điểm | 71% | 73% | 100% | 100% |
| Lật ngẫu nhiên 1% điểm | 1% | 2% | 100% | 100% |
| Nhiễu xám mức 0,2 | 21% | 97% | 100% | 100% |
| Nhiễu xám mức 0,3 | 0% | 0% | 100% | 100% |
| Làm mờ nhẹ | 0% | 0% | 100% | 100% |
| Lệch ngang 1 điểm | 0% | 0% | 100% | 100% |

(Nhiễu xám: cộng sai số ngẫu nhiên vào độ sáng, điểm đen là 1, điểm trắng là 0.)

Không lần nào đọc ra chương trình sai mà vẫn được nhận.

- **Đọc theo độ xám:** điểm nào "xám lưng chừng" thì thử cả hai khả năng. Chỉ sửa
  bộ đọc, không đổi định dạng.
- **Phóng to:** vẽ mỗi bit thành ô 4×4 hoặc 8×8, lúc đọc lấy trung bình. Cũng không
  đổi định dạng. Hai cột này kèm đọc theo độ xám.
- **Lưu ý quan trọng:** nhiễu trong bài đo rơi độc lập vào từng điểm nên phóng to
  triệt được. Model sinh ảnh thường sai **cả mảng**; khi đó phóng to giúp ít hơn
  nhiều. Chưa thử với model thật nào.
- Ba cách mới chỉ là bản thử trong bài đo, chưa đưa vào sản phẩm.
- Nếu ảnh đến từ chụp màn hình hay máy ảnh (co giãn, xoay, cắt lệch) thì cần thêm
  mốc ở góc như mã QR. Chưa đo.

## 2. Điều quan trọng nhất: đừng bắt model vẽ các bit kiểm tra

Trong ảnh hiện tại, một phần bit là bit kiểm tra, tính chính xác từ toàn bộ nội
dung. Model sinh học theo xác suất, rất khó tính đúng tuyệt đối những bit này, và
chỉ cần sai là ảnh bị từ chối. Mà cũng không cần: phần mềm tính được chúng tức thì.

Nên tách làm hai:

- **Model sinh:** chỉ phần nội dung chương trình.
- **Công cụ đóng gói:** tự thêm bit kiểm tra và xuất ra ảnh định dạng hiện tại.

## 3. Chống lỗi theo ba lớp

**Lớp 1 — đọc ảnh tốt hơn** (làm được ngay, không đổi định dạng): phóng to và đọc
theo độ xám.

**Lớp 2 — ảnh dành riêng cho model** (định dạng mới, vẫn đọc được ảnh cũ): mỗi lệnh
là một ô, mỗi phần của lệnh (làm gì, ghi vào đâu, lấy từ đâu) là một hình mẫu chọn
trong bộ mẫu khác nhau rõ rệt. Đọc bằng cách chọn mẫu giống nhất; mẫu nào mập mờ
thì biết là mập mờ. Model chỉ việc vẽ hình quen, không phải tính gì.

**Lớp 3 — chạy thử để lọc.** Sinh nhiều bản cho cùng một yêu cầu, chạy hết trên
card cùng lúc, giữ bản qua được ví dụ mẫu hoặc được nhiều bản cùng cho một kết quả.
Đây là lớp duy nhất bắt được lỗi "chạy được nhưng sai ý". Lần đo trước: 64 chương
trình chạy một lượt mất khoảng 0,5 ms (bản thử, xem
[tư vấn chức năng](TU_VAN_TINH_NANG.md), mục 5).

Cảnh báo: định dạng ở lớp 2 bỏ mã kiểm tra toàn ảnh, nên một ô đọc nhầm có thể
thành chương trình hợp lệ nhưng sai. Lớp 3 là bắt buộc đi kèm.

## 4. Sinh song song

**Giữa các chương trình:** dễ. Mỗi ảnh độc lập, sinh cả lô một lần.

**Bên trong một chương trình:** dùng loại model điền nhiều ô cùng lúc rồi sửa dần
(khuếch tán trên ký hiệu, ví dụ MaskGIT hay LLaDA), thay vì viết từng chữ. Định
dạng phải tạo điều kiện:

- Không ghi "nhảy tới lệnh số 17". Dùng ô mở khối và đóng khối, công cụ tự tính
  chỗ nhảy. Nếu không, mọi ô phải khớp số thứ tự với nhau.
- Hằng số để riêng một bảng.
- Bài lớn chia thành nhiều mảnh nhỏ (xử lý từng phần tử, gộp, tổng dồn), sinh riêng
  từng mảnh rồi ghép.

**Model ảnh điểm hay model ô lệnh?** Chương trình thử chỉ khoảng 1.900 bit, nhưng
phóng 8 lần thành ảnh 512×312. Model sinh trên lưới ô lệnh có ít vị trí hơn rất
nhiều nên nhẹ và nhanh hơn; kết quả vẫn lưu thành ảnh. Tôi khuyên đi hướng này. Nếu
bắt buộc dùng model ảnh có sẵn thì dùng ô 8×8 (trùng cỡ nén của nhiều model ảnh
phổ biến; đây là suy đoán, chưa thử).

## 5. Dữ liệu để huấn luyện

- Tự sinh hàng loạt chương trình hợp lệ và biến thể, chạy thử để xác nhận.
- Model lớn chỉ dùng **lúc tạo dữ liệu** (viết mô tả cho từng chương trình), không
  dùng lúc chạy.
- Giới hạn: model nhỏ chỉ làm tốt các dạng bài đã học.

## 6. Thứ tự nên làm

1. Bộ đọc mới (phóng to, đọc theo độ xám). Nhỏ, có lợi ngay.
2. Bộ dữ liệu, rồi thử một model nhỏ sinh ô lệnh. Đo tỷ lệ chạy đúng ngay lần đầu.
3. Định dạng mới theo lớp 2, khi đã biết model thật hay sai kiểu gì.
