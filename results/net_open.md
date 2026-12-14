# Đo qua HTTP kiểu "khách đến đều" (2026-12-13)

## Vì sao cần bài này

Bài `results/net.md` cho mỗi kết nối chờ có trả lời mới gửi yêu cầu tiếp. Cách đo
đó (gọi là vòng kín) che mất thời gian xếp hàng: máy chủ chậm thì máy khách cũng
tự gửi chậm lại. Người dùng thật thì không chờ nhau. Ở bài này, yêu cầu được gửi
đều theo một tốc độ cố định, ví dụ 5.000 yêu cầu/giây. Thời gian chờ được tính từ
lúc yêu cầu *đáng lẽ được gửi* (vòng hở, tránh lỗi "coordinated omission").

## Cách đo

- Công cụ: `server/src/bin/load.rs` thêm `--rate R`. Tổng R yêu cầu/giây được
  chia đều cho 1024 kết nối, với lịch gửi so le giữa các kết nối.
- Nếu trả lời trước làm yêu cầu sau bị trễ, thời gian chờ được tính từ lúc đáng
  lẽ gửi. Nếu kết nối đang rảnh, thời gian chờ được tính từ lúc thực sự gửi. Lý do
  là đồng hồ hẹn giờ của Windows có thể dậy muộn tới khoảng 15 ms. Lần thử đầu
  chưa tách phần trễ này nên cả hai máy chủ đều hiện p50 khoảng 8 ms ở tải rất
  nhẹ: đó là lỗi đo, không phải máy chủ chậm.
- Lệnh: `python bench/net_open.py --max-wait-us 0 200`. Số thô ở
  `results/net_open.json`. Mỗi điểm đo là trung vị của 3 lần chạy; mỗi lần có
  1 giây làm nóng, sau đó đo 3 giây.
- Dữ liệu sinh với seed 2024. Mọi câu trả lời đều được so với NumPy.
- Máy: i5-13600K (20 luồng), RTX 4070, Windows 11. Máy khách và máy chủ chạy
  **cùng máy**. Máy đang bận với CPU khoảng 51–52%.
- Lần chạy đầu bị Windows báo hết bộ đệm mạng (lỗi 10055) ở việc nặng, 5.000/s.
  Từ lần đó, công cụ ghi lại điểm hỏng và cho phép chạy tiếp từ điểm hỏng. Lần
  chạy lại không còn điểm nào hỏng.

## Kết quả

Đơn vị: mili giây. p50 nghĩa là một nửa số yêu cầu xong trong mức này; p99 nghĩa
là 99% số yêu cầu xong trong mức này. "chờ 0" và "chờ 200" là thời gian máy chủ
SynBit chờ gom thêm yêu cầu vào lô (0 hoặc 200 micro giây).

### Việc nặng: quét 262.144 số, chia việc cho nhiều luồng card

| Yêu cầu/giây | SynBit chờ 0 (p50 / p99) | SynBit chờ 200 (p50 / p99) | Node 20 tiến trình (p50 / p99) |
|---|---|---|---|
| 500 | 7,4 / 15 | 3,9 / 12 | 3,9 / 20 |
| 2.000 | 4,7 / 18 | 2,3 / 11 | 3,3 / 65 |
| 5.000 | 3,9 / 31 | 2,8 / 12 | **240 / 2.273** (quá tải) |
| 10.000 | 3,3 / 11 | 3,2 / 19 | 2.080 / 4.909 |
| 20.000 | 3,2 / 123 | 2,4 / 43 | 2.284 / 4.144 |
| 40.000 | 8,4 / 190 | 5,3 / 556 | 7.432 / 10.965 |

### Việc nhẹ: tìm nhị phân trong 1 triệu số

| Yêu cầu/giây | SynBit chờ 0 | SynBit chờ 200 | Node 20 tiến trình |
|---|---|---|---|
| 1.000 | 0,7 / 3,9 | 0,7 / 12 | 1,8 / 8,9 |
| 5.000 | 1,0 / 6,5 | 1,2 / 12 | 1,9 / 9,5 |
| 20.000 | 2,3 / 42 | 3,0 / 48 | 1,7 / 10 |
| 50.000 | 11 / 532 | 9,0 / 550 | 4,7 / 384 |
| 100.000 | 1.653 / 3.162 | 1.916 / 3.842 | 1.673 / 3.961 |

## Đọc kết quả

- **Việc nặng:** Node bắt đầu quá tải từ khoảng 5.000 yêu cầu/giây. Ở mức đó,
  một nửa số người dùng phải chờ hơn 0,24 giây. SynBit vẫn giữ p50 khoảng 2–3 ms
  tới 20.000 yêu cầu/giây, tức chịu tải gấp khoảng **4–8 lần** với thời gian chờ
  chấp nhận được.
- **Việc nhẹ:** hai bên tương đương và cùng nghẽn quanh 50.000 yêu cầu/giây. Ở
  20.000 yêu cầu/giây, p99 của Node thấp hơn (10 ms so với 42–48 ms). Vì máy
  khách và máy chủ chạy chung máy, giới hạn này có thể do HTTP và CPU chung, chưa
  chắc do việc tính.
- **Tải thấp lại chậm hơn tải vừa** ở việc nặng: SynBit chờ 0 có p50 7,4 ms ở
  500/s nhưng chỉ 3,3 ms ở 10.000/s. Nghi ngờ card hạ xung nhịp khi rảnh. Điều
  này **chưa được chứng minh**.
- **Thời gian chờ gom lô:** không có mức tốt cho mọi trường hợp. Chờ 200 µs tốt
  hơn với việc nặng ở tải vừa; chờ 0 tốt hơn với việc nhẹ ở tải thấp và với việc
  nặng ở 40.000/s. Đây là lý do nên tự chỉnh thời gian chờ theo tải. Tuy vậy,
  chênh lệch vẫn nhỏ so với mức dao động giữa các lần đo.
- **Đuôi dài:** p99.9 thường là 50–100 ms, kể cả khi tải nhẹ và ở cả hai máy
  chủ. Nhiều khả năng nguyên nhân là máy đang bận, không riêng do SynBit.

## Giới hạn

- Chạy cùng máy, máy bận và chỉ có một lượt đo đầy đủ. Chỉ nên tin các chênh
  lệch lớn, như Node quá tải ở việc nặng.
- Lịch gửi đều, không ngẫu nhiên kiểu Poisson. Lưu lượng thật dồn cục hơn nên
  đuôi có thể dài hơn.
- Chưa đo qua mạng thật giữa hai máy, chưa đo HTTPS và chưa đo `/batch`.
