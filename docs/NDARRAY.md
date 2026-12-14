# Mảng nhiều chiều (`synbit/ndarray.py`)

Lớp này thêm "hình dạng" (số hàng, số cột, số lớp...) lên mảng một chiều của
[`synbit/array.py`](ARRAY.md). Cách viết giống NumPy.

```python
import synbit.array as sb
import synbit.ndarray as nd

sb.use("gpu")                                   # hoặc "vulkan", "cpu"
a = nd.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # hình dạng (2, 3)
b = (a.T @ a + a.sum(axis=0)) * 2               # ghi lại, chỉ chạy khi đọc giá trị
print(b.shape, b.tolist())
```

## Có gì

| Nhóm | Phép |
|---|---|
| Tạo | `array`, `asarray`, `zeros`, `ones`, `full`, `arange`, `eye`, `zeros_like`, `ones_like` |
| Đổi hình | `reshape` (có `-1`), `ravel`, `transpose`, `T`, `swapaxes`, `moveaxis`, `expand_dims`, `squeeze`, `broadcast_to` |
| Lấy phần tử | số nguyên, lát cắt (kể cả bước âm), `...`, `None` |
| Từng phần tử | `+ - * / // % **`, so sánh, `& \| ^ ~ << >>`, `where`, `minimum`, `maximum`, `clip`; tự giãn hình dạng theo quy tắc NumPy |
| Gộp theo trục | `sum`, `min`, `max`, `mean`, `any`, `all` (có `axis`, `keepdims`) |
| Ma trận | `@` / `matmul` (kể cả theo lô), `dot`, `outer`, `diagonal`, `trace` |
| Ghép | `concatenate`, `stack` |
| Đánh giá gộp | `eval(*arrays)` |

## Cách làm

- Dữ liệu là một dãy xếp theo hàng, kèm hình dạng. Đổi hình không chép dữ liệu.
- Chuyển vị, cắt lát, tự giãn là "đọc theo chỉ số": chưa làm ngay, được gộp vào phép tính đứng sau.
- Gộp theo trục: mỗi luồng tính một ô kết quả, đọc thẳng theo bước nhảy nên không cần chuyển vị trước.
- Nhân ma trận: mỗi ô kết quả cộng lần lượt theo chỉ số 0, 1, 2... Bình thường mỗi luồng tính một ô.
  Trên card, khi tắt kiểm lại (`verify=False`) và kết quả từ 2^20 ô (1024×1024) trở lên, mỗi luồng tính một khối
  4×4 ô, nên mỗi số đọc ra được dùng 4 lần; thứ tự cộng từng ô không đổi nên kết quả giống từng bit.
  Khi còn kiểm lại thì dùng cách một ô, vì kernel ghi mảng phải được CPU chạy lại toàn bộ.
- Tắt kiểm lại thì kết quả trung gian nằm trên card, chỉ tải về khi đọc.
- Dùng `nd.eval(a, b, ...)` để gộp nhiều phép tính từng phần tử đang chờ thành một lần gọi card.
- Với `sb.use(..., per_thread=True)`, mọi luồng đều có phiên riêng và chạy song song thật; với `Context(..., devices="all")` hoặc `devices=[...]`, mảng đủ lớn tự chia theo hàng cho phép từng phần tử, gộp theo trục khác 0 và nhân ma trận hai chiều, giữ kết quả đúng từng bit như một card.

Vì thứ tự cộng cố định, `cpu`, `gpu`, `vulkan` cho kết quả giống nhau đến từng bit với số thực.
NumPy cộng theo thứ tự khác nên số thực có thể lệch ở các chữ số cuối.

## Khác NumPy

- Kiểu: `i32`, `u32`, `f32`, `bool`; không tự trộn kiểu (dùng `astype`). Số nguyên tràn thì quay vòng 32 bit.
- Mảng không sửa được (không có `a[0] = 1`); dùng `where` để tạo mảng mới.
- Không có mảng 0 chiều: gộp hết cho ra một số; `squeeze` mảng toàn chiều 1 cho hình `(1,)`.
- Chỉ số chỉ nhận số nguyên, lát cắt, `...`, `None` (chưa lấy theo danh sách hay mặt nạ).
- `argmax`, `argmin` chỉ trên cả mảng. `mean` chỉ cho `f32`.
- Tối đa 2^31 − 1 phần tử.
- Hai mảng thuộc hai phiên (context) khác nhau không tính chung được. Danh sách và mảng NumPy đi
  theo phiên của mảng đứng cùng; `zeros`, `ones` nhận `context`, `zeros_like`, `ones_like` theo mảng mẫu.
  `eye`, `arange`, `full` luôn dùng phiên mặc định.

## Tốc độ

Khi tắt kiểm lại (`verify=False`), card nhanh hơn NumPy ở nhân ma trận lớn (cạnh 1024 trở lên).
Ma trận nhỏ, cộng theo cột và chuyển vị rồi cộng thì NumPy thường vẫn nhanh hơn, vì mỗi lời gọi lên
card có chi phí cố định ([số đo](../results/ndarray.md)). Dùng lớp này khi phép tính nặng, dữ liệu đã nằm trên card hoặc cần
kết quả giống nhau giữa các máy.

## Kiểm tra

```
python -m unittest tests.test_ndarray
```
