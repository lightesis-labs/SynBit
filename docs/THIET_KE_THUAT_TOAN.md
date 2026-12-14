# Thiết kế thuật toán để chạy bằng SynBit

Tài liệu này hướng dẫn biến một đoạn mã tuần tự (làm từng việc một) thành thuật toán chạy song song bằng SynBit. Các ví dụ dùng Python; viết bằng TypeScript/JavaScript thì cách nghĩ giống hệt ([NODE.md](NODE.md)).

Mọi khối mã Python trong tài liệu được chạy lại bằng `tests/test_design_guide.py`, theo thứ tự từ trên xuống. Ví dụ dùng `backend="cpu"` để máy nào cũng chạy được; đổi thành `"gpu"` (card NVIDIA) hoặc `"vulkan"` để chạy trên card, kết quả giống từng bit.

## 1. Ý chính

Bạn viết hàm cho **một** phần tử. SynBit gọi hàm đó `n` lần cùng lúc, mỗi lần là một *luồng* có số thứ tự `i` từ 0 đến `n-1`. Giá trị hàm trả về được ghi vào ô thứ `i` của kết quả.

Trong một lần chạy, các luồng **không biết kết quả của nhau**. Vì vậy câu hỏi đầu tiên luôn là: *việc số `i` có cần kết quả của việc số `i-1` không?*

```mermaid
flowchart TD
    A["Vòng lặp cần chuyển"] --> B{"Mỗi phần tử tính riêng được?"}
    B -->|"Có"| C["Mục 2: một luồng một phần tử"]
    B -->|"Không"| D{"Kiểu phụ thuộc?"}
    D -->|"Gộp tất cả"| E["Mục 3: gộp"]
    D -->|"Đếm theo nhóm"| F["Mục 4: cộng nguyên tử"]
    D -->|"Cộng dồn, sắp xếp, ghép"| G["Mục 5: mảnh ghép sẵn"]
    D -->|"Lặp nhiều bước"| H["Mục 6: đọc cũ, ghi mới"]
```

## 2. Mỗi phần tử tính riêng: chuyển thẳng

Mã tuần tự:

```python
def tuan_tu(x, a):
    out = []
    for i in range(len(x)):
        out.append(x[i] * a + 1.0)
    return out
```

Bỏ vòng lặp ngoài, phần thân vòng lặp trở thành hàm:

```python
import numpy as np
import synbit

p = synbit.compile_source('''
def scale(i: index, x: f32s, a: f32) -> f32:
    return x[i] * a + 1.0
''')

x = np.arange(1000, dtype=np.float32)
out = synbit.run(p, len(x), scalars=[2.0], arrays=[x.view(np.uint32)], backend="cpu")
assert out.view(np.float32)[3] == 7.0
```

Hai điều cần nhớ khi gọi `synbit.run`:

- `scalars` và `arrays` là hai danh sách, mỗi danh sách theo đúng thứ tự trong khai báo hàm.
- Mảng vào và ra đều ở dạng `uint32` (32 bit thô). Với `float32` hay `int32`, dùng `.view(...)` để đổi cách đọc, không chép dữ liệu. Kiểu khai báo trong hàm (`f32s`, `i32s`) quyết định cách tính.

Dữ liệu nhiều chiều được trải thành mảng một chiều: điểm ảnh `(hàng, cột)` là `i = hàng * rong + cột`, trong hàm lấy lại bằng `i // rong` và `i % rong`.

## 3. Gộp tất cả thành một (tổng, lớn nhất, nhỏ nhất)

Hai cách **không nên**:

- Một luồng chạy `for` qua cả mảng: đúng nhưng bỏ phí card. Đo cộng 4 triệu số: khoảng 290 ms, so với 0,2 đến 0,4 ms khi chia việc ([nguồn](TU_VAN_SONG_SONG.md)).
- Mọi luồng cùng `out[0] += x[i]`: **ra kết quả sai mà không báo lỗi**, vì các luồng ghi đè nhau.

Cách đơn giản nhất là dùng mảnh ghép sẵn:

```python
from synbit.blocks import Flow

data = np.arange(1000, dtype=np.int32)
tong = Flow("i32").filter("x % 2 == 0").map("x * x").reduce(data, "add", backend="cpu")
assert tong == sum(v * v for v in range(0, 1000, 2))
```

Nếu cần tự viết: chia mảng cho `T` luồng, mỗi luồng cộng phần của mình, rồi chạy thêm một lần để cộng `T` kết quả đó.

```python
p = synbit.compile_source('''
def part(t: index, a: i32s, workers: i32) -> i32:
    s = 0
    k = t
    while k < len(a):
        s += a[k]
        k += workers
    return s
''')

lop = data.view(np.uint32)
while len(lop) > 1:
    T = max(1, len(lop) // 32)
    lop = synbit.run(p, T, scalars=[T], arrays=[lop], backend="cpu")
assert lop.view(np.int32)[0] == data.sum()
```

Luồng `t` đọc các ô `t, t+T, t+2T…` nên các luồng đứng cạnh nhau đọc ô cạnh nhau, là cách card đọc nhanh nhất.

**Số thực:** đổi thứ tự cộng thì kết quả làm tròn có thể khác vài chữ số cuối so với vòng `for`. SynBit giữ một thứ tự cố định nên mọi nơi chạy giống nhau, nhưng đừng đòi trùng từng bit với bản tuần tự.

## 4. Nhiều luồng ghi chung một ô: đếm theo nhóm

Dùng `atomic_add`, `atomic_min`, `atomic_max` (chỉ cho số nguyên). Ví dụ đếm có bao nhiêu số rơi vào mỗi khoảng:

```python
p = synbit.compile_source('''
def histogram(i: index, a: u32s, dem: u32s) -> None:
    atomic_add(dem, a[i] % u32(len(dem)), u32(1))
''')

a = np.arange(10_000, dtype=np.uint32)
dem = np.zeros(10, np.uint32)
synbit.run(p, len(a), arrays=[a, dem], backend="cpu")
assert dem.tolist() == [1000] * 10
```

Muốn biết hàm có ghi đè nhau không, chạy thử trên dữ liệu nhỏ:

```python
from synbit import races

sai = synbit.compile_source('''
def histogram(i: index, a: u32s, dem: u32s) -> None:
    dem[a[i] % u32(len(dem))] += u32(1)
''')
nho = np.arange(100, dtype=np.uint32)
assert races.check(sai, 100, arrays=[nho, dem])   # có ghi đè
assert not races.check(p, 100, arrays=[nho, dem])  # bản dùng atomic thì không
```

`races.check` chỉ thấy lỗi xảy ra trên dữ liệu đã thử. Chi tiết: [ATOMIC.md](ATOMIC.md).

## 5. Cộng dồn, sắp xếp, gom nhóm, ghép bảng: dùng mảnh ghép sẵn

Những việc này trông tuần tự nhưng đã có cách làm song song viết sẵn. Đừng viết lại.

```python
from synbit.tables import sort, group_by

so_du = Flow("i32").scan(np.array([5, -2, 7, 1], np.int32), "add", backend="cpu")
assert np.asarray(so_du).tolist() == [5, 3, 10, 11]

khoa = np.array([3, 1, 3, 2, 1], np.int32)
tien = np.array([10, 20, 30, 40, 50], np.int32)
assert np.asarray(sort(khoa, backend="cpu")).tolist() == [1, 1, 2, 3, 3]
nhom = group_by(khoa, tien, ("add",), backend="cpu")
assert np.asarray(nhom["add"]).tolist() == [70, 40, 40]
```

Khi chạy trên card, kết quả của các mảnh ghép có thể vẫn nằm trên card. `np.asarray(...)` chép nó về máy.

Danh sách đầy đủ: [BLOCKS.md](BLOCKS.md). Tính mảng kiểu NumPy: [ARRAY.md](ARRAY.md).

## 6. Lặp nhiều bước: đọc bản cũ, ghi bản mới

Mô phỏng, làm mịn, lan truyền trên đồ thị: bước sau cần kết quả bước trước. Mỗi bước là **một lần chạy**, vòng lặp theo bước nằm ở bên ngoài. Trong mỗi bước, chỉ đọc bản cũ và trả về bản mới.

```python
p = synbit.compile_source('''
def smooth(i: index, cu: f32s) -> f32:
    trai = cu[max(i - 1, 0)]
    phai = cu[min(i + 1, len(cu) - 1)]
    return (trai + cu[i] + phai) / 3.0
''')

dau = np.zeros(100, np.float32)
dau[50] = 300.0
cur = dau.view(np.uint32)
for buoc in range(10):
    cur = synbit.run(p, len(cur), arrays=[cur], backend="cpu")
cur = cur.view(np.float32)
assert cur.argmax() == 50 and cur[0] == 0.0
```

Sửa ngay trên mảng đang đọc (`cu[i] = ...`) sẽ cho kết quả tùy luồng nào chạy trước.

## 7. Làm cho nhanh

Làm đúng trước, rồi mới tối ưu. Theo thứ tự lợi nhiều nhất:

1. **Chia việc đều.** 32 luồng cạnh nhau đi cùng nhau và phải chờ luồng lâu nhất. Xếp các việc dài như nhau đứng cạnh nhau.
2. **Xếp dữ liệu để luồng cạnh nhau đọc ô cạnh nhau.** Chấm điểm vector xếp theo cột nhanh hơn xếp theo hàng 2,4 đến 3,6 lần ([số đo](../results/vec_score.md)).
3. **Gộp bước.** Tính được trong một hàm thì đừng tách nhiều lần chạy. Mảnh ghép tự gộp `map` và `filter`.
4. **Giữ dữ liệu trên card** khi chạy nhiều bước. Chép qua lại thường tốn hơn tính ([BLOCKS.md](BLOCKS.md#tự-giữ-dữ-liệu-trên-card-và-tự-gộp-các-lời-gọi-rời)).
5. **Nhóm luồng cần đọc lại cùng dữ liệu** (ví dụ nhân ma trận chia ô): dùng vùng nhớ chung và `barrier()` ([SHARED.md](SHARED.md)).

## 8. Khi nào không nên chuyển

- Dữ liệu nhỏ (vài nghìn phần tử): chi phí gọi card lớn hơn việc cần làm.
- Phép đơn giản, chạy một lần trên mảng mới: chép dữ liệu tốn hơn tính, NumPy thường nhanh hơn.
- Mỗi bước phụ thuộc bước ngay trước và không gộp được (đọc tuần tự một giao thức, đi theo một danh sách liên kết).
- Cần cấp phát bộ nhớ khi đang chạy, đệ quy, chuỗi, số nguyên rất lớn, hoặc số thực 64 bit: SynBit không hỗ trợ.

Các số đo cụ thể, cả chỗ SynBit thua: [BENCHMARKS.md](BENCHMARKS.md).

## 9. Danh sách kiểm tra

1. Viết bản tuần tự bằng Python thường, giữ làm chuẩn đối chiếu.
2. Xác định một luồng làm việc gì và `n` là bao nhiêu.
3. Có luồng nào cần kết quả của luồng khác không? Nếu có, tách thành nhiều lần chạy hoặc dùng mảnh ghép.
4. Có ô nào nhiều luồng cùng ghi không? Nếu có, dùng `atomic_*` và thử `races.check`.
5. So kết quả với bản chuẩn, gồm cả các cỡ lẻ: 0, 1, 31, 33, 1000.
6. Đo trên card với cỡ dữ liệu thật, so cả với NumPy.

Ràng buộc của ngôn ngữ hàm (kiểu dữ liệu, câu lệnh được dùng): [AGENT_SPEC.md](AGENT_SPEC.md) và [FUNCTIONS.md](FUNCTIONS.md).
