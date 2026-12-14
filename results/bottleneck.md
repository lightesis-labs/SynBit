# Chỗ nghẽn thật khi chạy kernel Synbit

Cách tái tạo: `PYTHONPATH=. python bench/bottleneck_bench.py` (mất ~2 phút, chủ yếu do `run_default` ở 16M phần tử). Số lấy từ một lần chạy ngày 2026-12-13, card CUDA của máy dev. Ba kernel: `light` (a*3), `math` (hàm toán exp/sin/sqrt), `heavy` (nhiều phép tính trên mỗi phần tử).

## Thời gian từng bước (ms)

| n | kernel | chép lên | phóng | tính | chép về | `run` mặc định | `run` tắt kiểm | `run` giữ trên card |
|---|---|---|---|---|---|---|---|---|
| 10K | light | 0,014 | 0,04 | 0,03 | 0,022 | 1,9 | 0,14 | 0,10 |
| 1M | light | 0,55 | 0,06 | 0,05 | 1,47 | 255 | 8,5 | 0,64 |
| 1M | heavy | 1,94 | 0,18 | 0,82 | 6,89 | 857 | 18,4 | 4,7 |
| 16M | light | 23,4 | 0,13 | 0,38 | 41,0 | 19 185 | 444 | 4,6 |
| 16M | math | 32,6 | 0,40 | 0,64 | 120,7 | 19 658 | 585 | 5,0 |
| 16M | heavy | 34,2 | 0,24 | 2,80 | 85,8 | 20 103 | 254 | 13,1 |

Dịch (một lần mỗi kernel): 0,5–8 ms; nạp vào card: 8–19 ms.

## Kết luận

1. **Chỗ nghẽn lớn nhất là bước kiểm lại bằng CPU (`verify`, mặc định bật), không phải card.** Ở 16M phần tử, chạy mặc định ~19–20 s; tắt kiểm còn 0,25–0,6 s (nhanh hơn 35–80 lần). Nguyên nhân: mảng bị đổi sang JSON để CPU chạy lại (đã ghi ở knowledge). Cần truyền mảng bằng con trỏ.
2. **Khi đã tắt kiểm, nghẽn kế tiếp là chép dữ liệu qua PCIe/đổi dạng**: 16M `light` chép lên 23 ms + về 41 ms, trong khi card tính chỉ 0,38 ms (tỉ lệ ~170:1). `run_no_check` (444 ms) còn lớn hơn cả chép thuần vì có thêm đường đi qua Python.
3. **Phóng kernel rẻ** (0,04–0,4 ms) và **dịch/nạp chỉ trả một lần** (≤ ~27 ms): không phải chỗ cần tối ưu.
4. **Giữ dữ liệu trên card** (`stay_on_card`) cho 4,6–13 ms ở 16M — gần sát thời gian tính thật; so với chép đi chép về là nhanh hơn 100×+.
5. **Ghép (fuse) nhiều bước** vào một kernel: 5 bước ở 10K nhanh 3,9× (0,54→0,14 ms), 1M 1,3×, 16M 3,0× (648→216 ms), vì bớt phóng và bớt đọc/ghi bộ nhớ trung gian.

## Việc nên làm (xếp theo lợi)
- Truyền mảng bằng con trỏ cho bước kiểm (hoặc kiểm mẫu con) thay vì JSON.
- Khuyến khích dùng `DeviceArray`/giữ trên card cho chuỗi phép tính; ghép bước khi có thể.
- Tính-trên-card gần như không phải điểm nghẽn: tối ưu kernel chỉ đáng với kiểu `heavy`.

Lưu ý: số đo kernel_ms là thời gian card đồng bộ; một lần chạy, chưa lặp nhiều seed.

## Đo lại sau khi lõi Rust nhận mảng bằng con trỏ (2026-12-13)

Các số ở trên là trước khi sửa. Kết luận 1 (bước kiểm lại là chỗ nghẽn lớn nhất) **không còn đúng**.

Lệnh: `PYTHONPATH=. .venv/Scripts/python bench/bottleneck_bench.py --repeats 3`, số thô `results/bottleneck_2026-12-13_after_core.json`. Cùng máy dev (card rảnh khoảng 4% lúc bắt đầu), một lượt, trung vị 3 lần, 16 triệu phần tử, đơn vị ms:

| kernel | `run` mặc định | tắt kiểm lại | tắt kiểm lại và thống kê (giữ trên card) |
|---|---|---|---|
| light | 83 | 74 | 2,6 |
| math | 124 | 95 | 3,0 |
| heavy | 101 | 81 | 4,2 |

Chỗ nghẽn hiện nay là phần kèm theo `stats` (bật mặc định): tải cả kết quả về máy, đặt tên mảng theo nội dung và tính min/max/tổng trên CPU (đọc từ mã `synbit/agent.py`, chưa đo tách từng phần). Hướng sửa chưa làm: tính thống kê ngay trên card và giữ kết quả ở đó. Với số nguyên kết quả giống hệt; tổng f32 hiện cộng bằng f64 trên CPU, card phải tái hiện đúng từng bit mới được đưa vào mặc định.

Ghép 5 bước thành 1 kernel trong lượt này: 0,46 → 0,12 ms (10 nghìn), 4,2 → 1,8 ms (1 triệu), 54 → 34 ms (16 triệu).

Cập nhật cùng ngày: với `gpu`, phần tóm tắt nay tính ngay trên card (kết quả từ 131.072 phần tử, kernel không ghi mảng), giống hệt từng bit. Số đo mới: [card_summary.md](card_summary.md).
