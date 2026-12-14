# Mở và đóng nhiều phiên Vulkan trong một tiến trình

Ngày 13/12/2026, cửa sổ kiểm tra trên Windows 11, RTX 4070, trình điều khiển 610.88, Python 3.14.5, Rust 1.100.1. Mỗi cấu hình dùng một tiến trình Python mới. Mỗi vòng chỉ gọi `open` và `close`, không chạy chương trình GPU. Đo bằng đồng hồ `perf_counter`. Không có dữ liệu ngẫu nhiên.

| Cách cấp tài nguyên Vulkan | Số vòng | Trung vị đóng | Đóng lâu nhất |
|---|---:|---:|---:|
| Mỗi phiên mở mới toàn bộ | 45 | — | 6.617 ms |
| Dùng chung kết nối Vulkan (`VkInstance`), mỗi phiên tạo thiết bị logic | 39 | 19 ms | 1.177 ms |
| Dùng chung thiết bị logic và hàng đợi trên mỗi card | 150 | 0,443 ms | 1,510 ms |

Hai bản đầu dừng khi một lần đóng vượt 1 giây. Bản cuối có trung vị mở 0,286 ms. Phép thử xác nhận phần thiết lập riêng kết nối Vulkan chưa đủ để tránh lần đóng chậm. Chưa đo thời gian từng lời gọi bên trong trình điều khiển hoặc thử card khác.

Trong `rust/src/vulkan.rs`, mỗi phiên sở hữu bộ nhớ, chương trình đã dịch, vùng ghi lệnh và tín hiệu chờ riêng. Các phiên trên cùng card dùng một hàng đợi chung, có khóa khi gửi lệnh. Chúng vẫn chờ tín hiệu riêng nên một phiên có thể đóng mà các phiên khác tiếp tục dùng dữ liệu của mình. Nếu việc gửi hoặc chờ báo mất thiết bị, lần mở sau thử tạo thiết bị mới.

## Chạy lại

Sau khi dựng bằng `.venv\Scripts\python -m synbit.rust_core build`, chạy đoạn Python sau trong một tiến trình mới.

```python
from statistics import median
from time import perf_counter
from synbit.rust_core import vulkan_resident

opens, closes = [], []
for _ in range(150):
    start = perf_counter()
    ctx = vulkan_resident("open")["ctx"]
    mid = perf_counter()
    vulkan_resident("close", ctx=ctx)
    opens.append(1e3 * (mid - start))
    closes.append(1e3 * (perf_counter() - mid))
    if closes[-1] > 1000:
        break
print(len(closes), median(opens), median(closes), max(closes))
```

`tests/test_vulkan_lifecycle.py` kiểm tra 100 lần mở đóng khi phiên khác vẫn giữ mảng, từ chối chỉ số card sai, và chạy từ bốn luồng CPU để so kết quả với Python. Chạy cùng các bài đọc theo khối và mảnh ghép, đạt 60/60.
