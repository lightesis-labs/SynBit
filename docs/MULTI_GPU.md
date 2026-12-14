# Chia việc ra nhiều card đồ hoạ

Mục tiêu: máy có nhiều card thì một phép tính lớn được tự chia cho các card chạy cùng lúc, **kết quả đúng từng bit như chạy trên một card cùng loại**.

## Dùng thế nào

```python
from synbit.blocks import Flow
from synbit.multi import Cards

cards = Cards()                      # mọi card CUDA; Cards("vulkan") cho Vulkan
total = cards.reduce(Flow("f32").filter("x > 0.0").map("x * x"), data, "add")
kept = cards.collect(Flow("i32").filter("x > 0"), data)     # mảng NumPy
```

`Cards(backend, devices=None, min_part=1<<20, parts=2)`: `devices` là danh sách số thứ tự card (None: tất cả), `min_part` là số phần tử tối thiểu của một phần (dữ liệu nhỏ hơn hai phần thì chạy trên một card), `parts` là số phần cho mỗi card (card nhanh làm xong trước thì nhận thêm phần).

```mermaid
flowchart TD
    A["Dữ liệu ở máy"] --> B{"Đủ lớn và chia được?"}
    B -- "không" --> C["Chạy nguyên trên card đầu"]
    B -- "có" --> D["Cắt thành nhiều phần"]
    D --> E["Mỗi card một luồng, lấy dần từng phần"]
    E --> F["Ghép lại theo đúng thứ tự"]
```

## Cách chia từng phép (vì sao giữ đúng từng bit)

- **reduce / count**: một card gộp theo `T` "người làm", người `w` gộp các phần tử `w, w+T, w+2T, ...`. Cộng số thực đổi thứ tự là đổi kết quả, nên **không cắt dữ liệu thành đoạn liền**. Thay vào đó chia theo người làm: card nhận người `lo..hi-1` và đúng các phần tử của những người đó (gom lại ở máy). Kết quả tạm ghép lại theo thứ tự rồi gộp tiếp trên card đầu.
- **scan**: cắt đoạn liền tại bội của `chunk`. (1) mỗi card tính tổng từng khúc; (2) card đầu cộng dồn các tổng đó; (3) mỗi card điền kết quả phần của mình.
- **collect** (map/filter): cắt đoạn liền, ghép kết quả theo thứ tự.

## Kế hoạch và trường hợp khó (viết trước khi làm)

| Trường hợp | Cách xử lý |
| --- | --- |
| Mảng rỗng | Như `Flow`: cộng = 0, min/max = None, scan/collect = mảng rỗng |
| Đầu vào sai kiểu, nhiều chiều, biểu thức sai, tham số sai | Báo lỗi như `Flow`, trước khi chia |
| Biểu thức dùng vị trí `i` | Không chia (vị trí sẽ bị tính lại), chạy nguyên trên một card |
| Đầu vào là mảng đang nằm trên card | Từ chối, gọi `.get()` trước (tránh chép ngầm) |
| Dữ liệu nhỏ, hoặc chỉ có một card | Chạy nguyên trên một card |
| Một card lỗi giữa chừng | Chờ các card khác xong, báo lỗi, không trả kết quả thiếu |
| Nhiều luồng cùng gọi một `Cards` | Được; mỗi lần gọi dùng hàng lệnh riêng |
| Số thứ tự card không tồn tại, danh sách rỗng | Báo lỗi ngay khi tạo `Cards` |
| Chương trình / dữ liệu lưu từ trước | Không đổi định dạng chương trình, không đổi mã lệnh |

## Chưa làm

- Sắp xếp, gom nhóm, ghép bảng, ma trận, kernel tự viết, `Session` của AI và máy chủ gom lô vẫn dùng một card.
- Kết quả của `Cards` luôn chép về máy, chưa để lại trên card.

## Đo (13/12/2026)

Máy này chỉ có **một** card (RTX 4070, driver 610.88), nên chưa đo được tăng tốc thật khi có nhiều card. Số dưới đây là chi phí của việc chia khi chỉ có một card (`python bench/multi_bench.py`, seed 2026, kết quả đúng từng bit với `Flow`):

| Số phần tử | reduce (1 card / chia) | collect | scan |
| --- | --- | --- | --- |
| 4M | 7,7 / 6,6 ms | 13,9 / 14,6 ms | 21,5 / 19,4 ms |
| 16M | 20,9 / 23,0 ms | 47,4 / 59,3 ms | 67,7 / 158,4 ms |
| 64M | 200 / 248 ms | 488 / 488 ms | 675 / 772 ms |

Kết luận: chia không có lợi khi chỉ một card (scan 16M chậm hơn vì thêm bước cộng dồn); lợi ích chỉ kỳ vọng khi có từ 2 card trở lên và chưa được kiểm chứng. Cỡ khúc `chunk=1` bị từ chối (trước đây làm scan lặp vô tận).
