# Hàm phụ và thư viện hàm toán

Kernel Synbit vẫn là một hàm chạy mỗi luồng một lần. Từ nay trong cùng nguồn có thể viết thêm
**hàm phụ**, và có sẵn **thư viện hàm toán** (`abs floor ceil sqrt exp log sin cos tan pow`).

Cả hai được **chép thẳng vào kernel trước khi biên dịch** (`synbit/inline.py`, gọi từ
`synbit/desugar.py`). Vì vậy không thêm mã lệnh nào, định dạng chương trình vẫn là v2/v3 như cũ, trình biên dịch
Rust không phải sửa, và mọi nơi chạy (CPU tham chiếu, CUDA, Vulkan) cùng chạy đúng một dãy lệnh.

## Cách viết

```python
def square(v: f32) -> f32:
    return v * v

def first_above(a: i32s, limit: i32) -> i32:
    for j in range(len(a)):
        if a[j] > limit:
            return j
    return -1

def k(t: index, a: i32s, x: f32s) -> f32:
    return sqrt(square(x[t])) + f32(first_above(a, t))
```

Kernel là hàm có tham số đầu gắn `index`. Các hàm còn lại là hàm phụ. Hàm phụ cũng được nhận số thứ tự
luồng (`t: index`, bên trong là một `i32`); khi có nhiều hàm như vậy, kernel là hàm không bị hàm khác gọi.
Nếu còn hai hàm `index` không ai gọi thì vẫn báo lỗi.

## Luật (trình biên dịch báo lỗi rõ khi vi phạm)

- Hàm phụ chỉ thấy tham số và biến của chính nó, không thấy biến của kernel (tránh dùng nhầm).
- Tham số mảng phải truyền bằng tên mảng. Tham số số được tính một lần.
- Kiểu tham số theo đối số truyền vào, như mọi kiểu khác trong Synbit. Chú thích kiểu vẫn bắt buộc
  để người đọc biết ý định, nhưng chưa ép kiểu.
- Không đệ quy. Hàm trả về giá trị phải trả về ở mọi nhánh và không được ghi mảng (lời gọi được
  kéo lên trước câu lệnh dùng nó nên thứ tự ghi sẽ đổi). Hàm không trả gì (`-> None`) gọi như một câu lệnh.
- Trong vế phải của `and`/`or` và trong hai nhánh của `a if c else b`, lời gọi có thể gây lỗi (đọc mảng,
  vòng lặp) bị từ chối, giống `min`/`max`: lời gọi được chép ra trước câu lệnh nên sẽ chạy cả khi nhánh
  không được chọn. Đọc mảng viết thẳng trong nhánh (`a[i] if i < len(a) else 0`) thì chỉ chạy khi được chọn.
- Hàm phụ cùng tên với hàm thư viện thì hàm của bạn thắng.

## Thư viện hàm toán (`synbit/mathlib.py`)

Viết bằng chính Synbit, chỉ dùng cộng, nhân, chia IEEE nên **cùng từng bit trên mọi nơi chạy**.
Phần cứng có `sqrt`, `exp`, `sin` riêng nhưng kết quả khác nhau giữa các hãng, nên không dùng.

| Hàm | Kiểu | Độ chính xác đo được |
|---|---|---|
| `abs(x)` | i32 u32 f32 | đúng; `abs(-0.0)` là `+0.0` |
| `floor(x)`, `ceil(x)` | f32 | đúng (`ceil` là `-floor(-x)`, nên `ceil(-0.5)` là `-0.0` như NumPy) |
| `sqrt(x)` | f32 | lệch tối đa 1 ulp so với căn đúng |
| `exp(x)` | f32 | tối đa 1 ulp so với `float64` (thử 8000 điểm trong -103..88,7); so với `np.exp` float32 thấy tới 3 ulp vì chính NumPy f32 cũng sai số |
| `log(x)` | f32 | tối đa 2 ulp |
| `sin(x)`, `cos(x)` | f32 | sai số tuyệt đối dưới 1e-7 với \|x\| ≤ 8192; ngoài khoảng đó trả NaN |
| `tan(x)` | f32 | `sin(x) / cos(x)`: sai số tương đối dưới 1e-5 khi \|cos x\| > 0,01; gần điểm cực (cos ≈ 0) sai số tăng vì phép chia; NaN khi \|x\| > 8192 |
| `pow(x, y)` | f32 | tính qua `exp(y*log(x))`, sai số tương đối dưới 1e-6 trong thử nghiệm (y trong ±4), tăng khi \|y·log x\| lớn |

(1 ulp là khoảng cách giữa hai số f32 liền kề.) Giá trị đặc biệt theo IEEE: `sqrt(-1)` và `log(-1)` là NaN,
`log(0)` là -inf, `exp(100)` là inf, `pow(x, 0)` và `pow(1, y)` là 1.
Mỗi lời gọi chép cả thân hàm vào kernel (sqrt ≈ 150 lệnh, exp ≈ 210, log ≈ 195, sin/cos ≈ 105,
tan ≈ 190, pow ≈ 460), nên chậm hơn lệnh phần cứng một lệnh; đổi lại kết quả không phụ thuộc hãng card.

## Tốc độ (đo bằng `bench/math_bench.py`, kết quả `results/math_speed.md`)

RTX 4070 (driver 610.88), NumPy 2.5.5, một luồng CPU; n = 4.194.304 phần tử, lấy lần chạy nhanh nhất
trong 5 lần, dữ liệu đã nằm sẵn trên GPU CUDA:

- Mỗi hàm chạy trong khoảng 0,05–0,2 ms trên GPU, so với 25–130 ms của NumPy float32 (tức nhanh hơn
  vài trăm đến hơn nghìn lần). Con số này **so GPU với một luồng CPU**, không phải so cùng loại phần cứng.
- Kernel chỉ có một phép nhân cộng (`plain`) đã mất khoảng 0,12 ms vì bị chặn bởi băng thông bộ nhớ.
  Hàm toán dài 100–460 lệnh vẫn nằm cùng cỡ độ lớn, nghĩa là phần lớn chi phí tính toán bị che bởi
  việc đọc/ghi bộ nhớ ở n lớn. Với n nhỏ (262.144) mọi kernel đều ~0,02–0,05 ms: chủ yếu là chi phí phóng.
- **Chưa so với lệnh `sqrt`/`exp`/`sin` phần cứng** (chưa có kernel viết tay để so), nên chưa nói được
  thư viện chậm hơn phần cứng bao nhiêu; chỉ biết nó không làm kernel chậm đi rõ rệt ở bài băng thông bộ nhớ.
- Máy dùng chung với các việc khác nên số đo có nhiễu: trung vị 5 lần lệch tới vài lần giữa các lượt chạy
  (đã thử, xem nhật ký trong `docs/PAPER_NOTES.md` khi được ghi), vì vậy bảng dùng lần nhanh nhất. Cột
  Vulkan và `rust-cpu` chỉ để so cỡ độ lớn. Sai số so với NumPy float32 (tối đa 15 ulp cho `pow`,
  4–6 ulp cho `tan`/`cos`) gồm cả sai số của NumPy.
- Bài tính nặng hơn (nhiều hàm toán trong vòng lặp) chưa đo.

## Kiểm tra và dựng lại

`python -m unittest tests.test_functions`: hai trình biên dịch ra cùng chương trình, CPU/CUDA/Vulkan
cùng từng bit (RTX 4070), độ chính xác như bảng trên, và từng luật bị từ chối. Số ulp đo bằng
`float64` của NumPy làm chuẩn, hạt giống cố định trong test.

## Chưa làm

- Ép kiểu tham số theo chú thích. Đã cân nhắc và **chưa làm**: muốn ép thật phải thêm một nút khai báo
  kiểu vào cả hai trình biên dịch (đụng mã Rust, phải dựng lại DLL), hoặc chèn thêm một phép cộng
  (`p + i32(0)`, `p + 0.0`) cho mỗi tham số chỉ để bắt lỗi kiểu, tốn một lệnh mỗi tham số ở mọi lời gọi.
  Hiện lỗi sai kiểu vẫn bị bắt ở chỗ dùng (ví dụ trộn u32 với i32 trong phép dịch bit) chứ không ở chỗ gọi.
- `round`, số 64-bit, hàm phụ nhận mảng làm kết quả trả về.
- `sin`/`cos` cho \|x\| > 8192 (cần rút gọn góc nhiều bước hơn).
