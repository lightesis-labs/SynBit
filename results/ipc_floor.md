# Sàn độ trễ giữa hai chương trình trên cùng máy (2026-12-14)

Câu hỏi: đổi đường truyền thì nhanh được tới đâu, và card có đọc thẳng được
vùng nhớ dùng chung không?

## Cách đo

```
python bench/ipc_floor_bench.py --json results/ipc_floor.json
```

- Hai tiến trình: một bên gửi gói, bên kia gửi trả đúng gói đó; không tính gì.
  20.000 lượt đo sau 2.000 lượt làm nóng. Cả hai bên viết bằng Python, nên số
  của cách "quay chờ" gồm cả chi phí vòng lặp Python.
- Chép lên card: tiến trình khác ghi dữ liệu (seed 2024) vào vùng nhớ chung, rồi
  chép lên card khi chưa ghim và khi đã ghim (`cuMemHostRegister`, nghĩa là báo
  cho trình điều khiển để card đọc thẳng vùng đó). 15 lượt, lấy trung vị. Đọc
  ngược từ card về và so khớp toàn bộ.
- RTX 4070 (driver 610.88), i5-13600K, Windows 11 26300, Python 3.14.5, NumPy 2.5.4.
- Máy không vắng: card bận 56–74%, CPU 21–48% do việc khác. Chạy 3 lần; số thô
  `results/ipc_floor.json`, `ipc_floor_2.json`, `ipc_floor_3.json` (lần 1 chưa đo
  thời gian ghim).

## Một lượt đi về (micro giây, trung vị; khoảng của 3 lần)

| Cách truyền | 64 byte | 4 KB | 64 KB |
|---|---:|---:|---:|
| TCP trên cùng máy | 19–32 | 20–30 | 31–64 |
| Đường ống Windows (named pipe) | 16–23 | 43–55 | 58–75 |
| Vùng nhớ chung, ngủ rồi được đánh thức | 19–23 | 20–26 | 32–45 |
| Vùng nhớ chung, quay chờ | **0,8–0,9** | **1,7** | 14–17 |

p99 của "quay chờ" là 1–2 µs ở gói nhỏ; ở 64 KB là 29–157 µs. Ba cách còn lại có
p99 50–800 µs.

## Chép từ vùng nhớ chung lên card

| Cỡ | Chưa ghim | Đã ghim | Phí ghim (một lần) |
|---|---:|---:|---:|
| 4 KB | 12–560 µs (rất dao động) | 21–22 µs | 0,1–0,2 ms |
| 1 MB | 6,6–8,5 GB/s | 11–12 GB/s | 0,3 ms |
| 64 MB | 1,9–6,1 GB/s | 15–16 GB/s | 10 ms |

## Đọc kết quả

- **Chỉ đổi sang vùng nhớ chung chưa đủ.** Nếu bên nhận ngủ và phải được hệ điều
  hành đánh thức thì vẫn khoảng 20 µs, ngang TCP. Muốn 1–2 µs phải quay chờ, tức
  tốn một nhân CPU trong lúc chờ.
- **Card đọc được thẳng vùng nhớ chung do tiến trình khác ghi**, trên Windows
  này, sau khi ghim; nội dung khớp. Lượng lớn nhanh hơn 2,5–8 lần so với không
  ghim.
- **Gói nhỏ chép lên card tốn cỡ 20 µs bất kể nhỏ bao nhiêu**, nên nhiều yêu cầu
  nhỏ vẫn phải gom lại rồi chép một lần.

## Giới hạn

- Chưa đo giao thức hoàn chỉnh; đây là sàn của riêng đường truyền.
- Chưa đo Linux, chưa đo qua mạng thật, chưa đo cho card đọc dữ liệu tại chỗ
  trong RAM (không chép).
