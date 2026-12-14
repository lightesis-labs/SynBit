# `for`, `while` và cách nghĩ hợp với card đồ họa (12/12)

> **Bản tư vấn ngày 12/12.** Bộ mảnh ghép đề xuất ở đây đã được làm: xem [BLOCKS.md](BLOCKS.md). Hướng dẫn hiện hành: [THIET_KE_THUAT_TOAN.md](THIET_KE_THUAT_TOAN.md).

## 1. `for`/`while` có phải cách nghĩ tuần tự?

Một phần. Trong SynBit, vòng lớn "làm với từng phần tử" đã biến mất: mỗi phần tử là
một luồng, hàng chục nghìn luồng chạy cùng lúc. `for`/`while` bên trong chỉ là việc
riêng của một luồng. Chúng thành vấn đề khi người viết (hoặc AI) dùng chúng để:

- cho **một luồng** đi qua cả đống dữ liệu;
- để các luồng đứng cạnh nhau lặp **số lần rất khác nhau** (cả nhóm 32 luồng phải
  chờ luồng lâu nhất).

## 2. Đo thử trên máy này

Cùng đáp án, cùng khối lượng việc, chỉ khác cách xếp. RTX 4070, dữ liệu nằm sẵn trên
card, card đang dùng chung nên số dao động. Cách đo: `bench/parallel_patterns.py`.

| Việc | Cách viết | Thời gian |
|---|---|---:|
| Cộng 4 triệu số | một luồng, một vòng `for` | khoảng 290 ms |
| Cộng 4 triệu số | chia cho hàng nghìn luồng, gộp dần 3 đợt | 0,2 đến 0,4 ms |
| 1 triệu luồng, vòng lặp dài ngắn lẫn lộn | việc khác nhau đứng cạnh nhau | 0,56 đến 0,69 ms |
| Đúng từng ấy vòng lặp | việc giống nhau đứng cạnh nhau | 0,31 đến 0,44 ms |

Một thử nghiệm khác (phiên bạn) cho thấy **cách xếp dữ liệu** cũng rất đáng kể: chấm
điểm vector đạt 331 đến 414 GB/giây khi xếp theo cột, chỉ 115 đến 146 khi xếp theo
hàng ([số liệu](../results/vec_score.md)).

## 3. Hướng tốt hơn: nói "làm gì với cả khối dữ liệu"

Thay vì để AI viết từng vòng lặp, cho nó một bộ mảnh ghép:

| Mảnh | Nghĩa |
|---|---|
| map | làm cùng một việc trên từng phần tử |
| filter | giữ phần tử đạt điều kiện |
| reduce | gộp tất cả thành một (tổng, lớn nhất...) |
| scan | tổng dồn |
| group | đếm, cộng theo nhóm |
| sort, search, join | sắp xếp, tìm, ghép hai bảng |

Ví dụ "tổng bình phương các số dương":

```python
total = a.filter(lambda x: x > 0).map(lambda x: x * x).reduce(add)
```

Đây chỉ là hình dạng đề xuất, chưa chạy được. Người viết không nói bao nhiêu luồng,
luồng nào đọc đâu. Phần đó trình dịch lo:

1. **Gộp bước:** lọc, bình phương, cộng làm trong một lượt, không ghi kết quả tạm ra
   bộ nhớ.
2. **Chia luồng và xếp dữ liệu** hợp với card.
3. **Gom việc dài ngắn giống nhau** đứng cạnh nhau.
4. **Giữ dữ liệu trên card** suốt chuỗi bước.

Lợi thêm (dự đoán, chưa đo): AI viết ngắn hơn và ít sai chỉ số hơn. Các ngôn ngữ
như Futhark, hay thư viện JAX, đã đi theo hướng này.

`for`/`while` **vẫn nên giữ** cho việc mỗi phần tử một kiểu: vẽ Mandelbrot, tìm
trong bảng, duyệt đồ thị.

## 4. Làm từng bước

1. **Lớp mảnh ghép nằm trên ngôn ngữ hiện tại.** Mỗi chuỗi mảnh được dịch thành
   các chương trình bình thường. Không đổi định dạng ảnh, chương trình cũ vẫn chạy.
   Đã có sẵn một phần trong lớp dành cho AI (gộp, tổng dồn, chuỗi bước), nhưng chưa
   gộp bước và tổng dồn còn làm thừa việc.
2. **Thêm cho card:** bộ nhớ dùng chung trong nhóm, chờ nhau, cộng an toàn vào ô
   chung. Cần cho reduce, scan, sort, group thật nhanh. Đây là định dạng ảnh mới,
   vẫn đọc được ảnh cũ.
3. **Tự chọn cách chạy:** đo vài cách rồi nhớ cách nhanh nhất cho từng máy.
