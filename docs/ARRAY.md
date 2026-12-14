# synbit.array — viết như NumPy, chạy bằng kernel Synbit

Mục tiêu: model AI đã biết NumPy thì dùng được ngay, chỉ cần nhớ các điểm khác ở dưới.

```python
import numpy as np
import synbit.array as sb

sb.use("gpu")                                  # "cpu" (mặc định) | "gpu" (CUDA) | "vulkan"
x = sb.array(np.arange(-500, 500, dtype=np.float32))
y = sb.where(x > 0, x * 2 + 1, 0.0)            # chưa chạy gì: chỉ ghi lại phép tính
print(y.sum())                                 # một kernel vừa lọc, vừa tính, vừa cộng
print(y[:5], np.asarray(y).shape)              # lúc này y mới được tạo đầy đủ
```

## Có gì

- Tạo: `array/asarray(data, dtype=None)`, `arange`, `zeros`, `ones`, `full`, `zeros_like`, `ones_like`.
- Từng phần tử: `+ - * / // % ** & | ^ << >> ~ - abs`, so sánh, `where`, `minimum`, `maximum`, `clip`, `astype`, `logical_not`.
- Gộp: `sum min max mean any all argmin argmax count_nonzero dot`, `cumsum cummax cummin`.
- Lấy phần tử: `a[i]`, `a[2:10:3]`, `a[mảng chỉ số]`, `a[mặt nạ bool]`.
- Sắp xếp và bảng: `sort`, `argsort`, `unique`, `bincount`, `concatenate`, `diff`.
- Gộp và thiết bị: `eval(*arrays)`, `devices(backend)`.
- Nhiều chiều: xem `synbit/ndarray.py` (tài liệu riêng).

## Khác NumPy (phần cần nhớ)

| Điểm | synbit.array |
| --- | --- |
| Kiểu | chỉ `i32`, `u32`, `f32`, `bool`. Dữ liệu 64 bit bị đổi về 32 bit; số nguyên không vừa thì báo `OverflowError` |
| Trộn kiểu | hai mảng khác kiểu báo `TypeError`, tự gọi `astype`. Số Python theo kiểu của mảng; số thực không đi với mảng nguyên |
| Kích thước | một chiều; hai mảng phải dài bằng nhau, hoặc một bên là một số |
| Sửa tại chỗ | không có (`a[i] = v` báo lỗi); dùng `where` |
| `/`, `//`, `%` | `/` chỉ cho `f32`; `//` và `%` chỉ cho số nguyên |
| `**` | số mũ nguyên 0..8 |
| `sum` số nguyên | quay vòng trong 32 bit (NumPy nới lên 64 bit) |
| `sum` số thực | cộng theo một thứ tự cây cố định: mọi backend ra cùng từng bit, nhưng có thể lệch NumPy ở chữ số cuối |
| `mean` | chỉ cho `f32` |
| `<<`, `>>` | số bước dịch chỉ lấy 5 bit cuối (`x << 33` bằng `x << 1`); NumPy cho 0 khi dịch quá 31 |
| `astype` số thực sang nguyên | NaN hoặc ngoài khoảng ra 0 (khi đang là mảng). Còn `array(..., dtype=)` từ dữ liệu ngoài thì báo lỗi |
| `minimum`/`maximum` giữa `0.0` và `-0.0` | có thể chọn dấu khác NumPy |
| `sort` | trả mảng mới; thêm `descending=True` |
| Chưa có | `exp log sqrt sin...`, `float64`, `int64`, tham số `axis` |

## Khi nào thì chạy, và cách viết cho nhanh

- Kernel chỉ chạy khi cần giá trị: gộp, lấy phần tử, `np.asarray`, `print`, hoặc `.eval()`.
- Khi có nhiều mảng nhỏ cần tính cùng lúc, gọi `sb.eval(a, b, c)` (hoặc `ctx.eval(...)`) để gộp thành **một lần gọi card duy nhất** và đọc chung đầu vào; nếu vượt quá kích thước một kernel thì tự tách lô.
- Gộp thẳng trên biểu thức (`(a * b).sum()`) là nhanh nhất: kernel gộp luôn tối đa 32 phần tử trên mỗi luồng, không tạo mảng trung gian.
- Một biểu thức dùng nhiều lần thì gọi `.eval()` trước, nếu không nó được tính lại mỗi lần.
- Mảng đã tạo đầy đủ được tải về máy, tính mã nội dung và thống kê: tốn theo kích thước. Chỉ tạo khi thật cần.
- Chuỗi phép quá dài, hoặc quá nhiều mảng/số cho một kernel, tự cắt thành nhiều kernel.
- `backend="cpu"` là trình thông dịch kernel để kiểm tra với dữ liệu nhỏ, không phải đường chạy nhanh.
- `sort`, `argsort` (và phần sắp xếp của `unique`) trên mảng lớn (card NVIDIA hoặc Vulkan, ngữ cảnh một card) lấy thẳng dữ liệu trên card và để kết quả ở đó, không chép về máy. Với `verify=True`, kernel chạy sau trên kết quả vẫn tải nó về để đối chiếu, như với mọi kết quả nằm trên card.

## Ngữ cảnh, chạy song song, nhiều card

- `sb.use(backend, verify=True)` đổi ngữ cảnh mặc định; `with sb.Context("gpu") as ctx:` cho ngữ cảnh riêng. Mảng của hai ngữ cảnh không trộn được. Đóng ngữ cảnh thì không đọc mảng của nó được nữa.
- **Nhiều luồng chạy song song:** bật `sb.use("gpu", verify=False, per_thread=True)` hoặc tạo một `Context` riêng trong mỗi luồng. Mỗi phiên dùng một hàng lệnh CUDA riêng nên các luồng chạy đồng thời thật trên card mà không chặn nhau; còn nhiều luồng dùng chung một `Context` vẫn an toàn nhưng chạy lần lượt.
- **Chọn và chia nhiều card:** dùng `sb.devices("gpu")` để xem danh sách card, `Context("gpu", device=1)` để chọn một card, hoặc `Context("gpu", devices="all")` / `devices=[0, 1]` để tự chia mảng lớn (từ `min_part * số card` phần tử, mặc định `min_part = 262.144`) ra các card chạy song song. Thứ tự gộp cây đôi lũy thừa 2 giữ kết quả số thực đúng từng bit như chạy một card; các phép cần toàn mảng (`sort`, tra chỉ số ngẫu nhiên...) tự gom về card đầu khi dùng.
- `verify=True` chạy lại một phần luồng của mỗi kernel trên CPU tham chiếu; `"full"` chạy lại tất cả; `False` bỏ kiểm tra.
- Lỗi từ phiên chạy là `SynbitError`, có `.stage` (`request`, `compile`, `run`, `verify`). Ví dụ chỉ số ngoài mảng báo ở `run` trên mọi backend.
- Bộ nhớ: mảng là giá trị bất biến, được lưu theo mã nội dung trong `Session` và được trả ở lần gọi kế tiếp sau khi không còn mảng nào dùng (không trả ngay trong `__del__`, vì có thể treo máy). Nếu bạn tự truyền `session=` vào `Context` thì `Context` không xóa dữ liệu trong đó.

Kiểm tra: `python -m unittest tests.test_array`. Số đo: `results/array.md`.
