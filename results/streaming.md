# Xử lý dữ liệu lớn theo từng khúc (`synbit/streaming.py`)

Đọc mảng hoặc tệp `.npy` theo khúc: một luồng đọc trước trong khi card đang tính khúc
hiện tại, nên dữ liệu không cần nằm hết trong RAM hay bộ nhớ card. Có `reduce`,
`count`, `collect`. Test: `python -m unittest tests.test_streaming tests.test_flow_stream`.

Với đường dẫn tệp nhiều khúc trên CUDA và `ahead` > 0, phần đọc dùng `FileReader`
([fileio.md](fileio.md)): RAM ghim, luân phiên hai vùng đầu vào trên card. Truyền mảng
`memmap` thay vì đường dẫn khi cần đọc đúng lát cắt hoặc các thay đổi riêng trên mảng.

```python
from synbit import streaming
from synbit.blocks import Flow

streaming.reduce(Flow("f32").filter("x > 0.0").map("x * x"), "data.npy", "add", backend="gpu")
```

## Số đo (2026-12-13)

`python bench/streaming_bench.py 256` → [streaming.json](streaming.json) (giữ lần chạy sau).
256 triệu số f32 (khoảng 1 GB, seed 2026), khúc 4M số, trung vị 5 lần, chạy bộ đo 2 lần.
RTX 4070, driver 610.88, Windows 11, Python 3.14. Card đang bận 18–30% do việc khác trên
máy (`nvidia-smi` trước mỗi lượt) nên số còn dao động. Tệp vừa được ghi nên còn trong bộ
đệm của Windows: đây không phải tốc độ đọc ổ đĩa.

| Đường chạy | Theo khúc, đọc trước 2 khúc (ms) | Theo khúc, đọc trước 1 khúc (ms) | Cả mảng trong RAM (ms) |
|---|---|---|---|
| CUDA | 740–810 | 700–790 | 440–475 |
| Vulkan | 2350–2570 | 1930–2350 | 770–780 |

Lượt đo trước (03:02 cùng ngày) trùng lúc một phiên kiểm tra đang chạy tải card nên bị
bỏ: phần lớn số khi đó cao hơn, rõ nhất ở cột "cả mảng" (580–630 CUDA, 890–1100 Vulkan).

## Đọc số liệu thế nào

- Cả bốn kết quả cộng giống nhau giữa CUDA và Vulkan, giữa hai độ sâu đọc trước.
- Chia khúc **không** làm nhanh hơn khi dữ liệu vừa RAM. Lợi ích là xử lý được dữ liệu
  lớn hơn RAM / bộ nhớ card.
- Với đường dẫn tệp trên CUDA, cả hai giá trị dương của `ahead` đều dùng cùng cách: đọc
  trước một khúc vào vùng thứ hai trên card. Hai cột CUDA đo lại cùng một cách đọc, nên
  chênh lệch giữa chúng phản ánh dao động khi đo. Hai cột Vulkan dùng độ sâu đọc trước khác nhau.
  Phép đo có mốc tuần tự `ahead=0` nằm trong [tài liệu mảnh ghép](../docs/BLOCKS.md#chi-phí-lấy-dữ-liệu-trên-rtx-4070).
- CPU không đo: đây là đường đối chiếu, mất khoảng 3,6 giây cho một khúc 4M số.

## Chưa làm

- Đo với tệp chưa nằm trong bộ đệm và tệp lớn hơn RAM.
- Chưa tìm nguyên nhân Vulkan chia khúc chậm hơn nhiều.
