# AI viết SynBit so với công cụ GPU khác (đo ngày 2026-12-13)

## Cách đo

- 16 bài khó hơn bộ cũ, mỗi bài một kernel: nhân 64 bit, lũy thừa modulo, khoảng cách sửa chuỗi, dãy tăng dài nhất,
  ma trận thưa, gom theo nhóm, CRC32, điểm trong đa giác, đổi số ngày ra lịch... (`bench/llm_compare_tasks.py`).
- Cùng đề, cùng dữ liệu (seed 20261213), cùng đáp án chuẩn viết bằng Python, chạy trên card. Sai thì đưa lỗi lại,
  tối đa 2 lần. Mỗi cấu hình chạy 3 lượt (48 bài).
- 5 cấu hình: `synbit-doc` (kèm mô tả ngôn ngữ `results/llm_write/spec_with_library.md`), `synbit` (chỉ một câu),
  `cuda`, `warp`, `taichi` (chỉ vài câu về cách gọi, không có tài liệu).
- RTX 4070, driver 610.88; Python 3.12.12, warp-lang 1.20.1, taichi 1.7.4, NVRTC 12.9.86, NumPy 2.5.5;
  Claude Code CLI 2.1.346.

## Kết quả

Token là trung bình một lượt 16 bài (gồm cả các lần sửa).

| Model | Cấu hình | Đúng ngay | Sau sửa | Lần gọi | Token vào | Token ra |
|---|---|---|---|---|---|---|
| Sonnet 5.5 | cuda | 48/48 | 48/48 | 48 | 13.561 | 10.422 |
| Sonnet 5.5 | taichi | 48/48 | 48/48 | 48 | 14.291 | 11.316 |
| Sonnet 5.5 | **synbit-doc** | 46/48 | 48/48 | 50 | 26.538 | 7.346 |
| Sonnet 5.5 | warp | 39/48 | 48/48 | 57 | 16.653 | 10.637 |
| Sonnet 5.5 | **synbit** | 34/48 | 48/48 | 68 | 20.330 | 11.711 |
| Haiku 5.5 | cuda | 48/48 | 48/48 | 48 | 13.914 | 14.426 |
| Haiku 5.5 | warp | 48/48 | 48/48 | 48 | 13.469 | 19.580 |
| Haiku 5.5 | taichi | 47/48 | 48/48 | 49 | 14.950 | 17.847 |
| Haiku 5.5 | **synbit-doc** | 42/48 | 47/48 | 57 | 31.704 | 24.567 |
| Haiku 5.5 | **synbit** | 21/48 | 44/48 | 89 | 29.260 | 36.839 |

## Rút ra

- **SynBit chưa phải công cụ AI viết đúng nhất.** CUDA và Taichi đúng gần như tuyệt đối dù không đưa tài liệu; model
  đã học chúng khi huấn luyện.
- Tài liệu SynBit giúp rất nhiều (Sonnet 34 → 46, Haiku 21 → 42 trên 48) nhưng gần gấp đôi token vào.
- Điểm được: Sonnet viết SynBit ngắn nhất (token ra ít hơn CUDA khoảng 30%). Haiku thì ngược lại.
- Kết quả cũ "16/16" là do bộ bài dễ.

## Lỗi khi viết SynBit (đếm mọi lần thử bị từ chối, cả hai cấu hình SynBit)

| Lỗi | Số lần | Ghi chú |
|---|---|---|
| Trộn `i32`/`u32` | 20 | SynBit không tự đổi kiểu |
| Gán có ghi kiểu `x: u32 = ...` | 9 | chưa hỗ trợ; trong hàm phụ còn báo lỗi gây hiểu nhầm `unknown name u32` (thêm 6 lần) |
| Biểu thức `a if c else b` | 7 | chưa hỗ trợ |
| Danh sách nhỏ trong kernel | 6 | chưa hỗ trợ |
| "expected exactly one kernel" | 6 | ví dụ hàm phụ nhận `t: index` |
| Phép `~` | 2 | chưa hỗ trợ |

Warp: 8 trong 9 lỗi là cộng dồn vào biến hằng trong vòng lặp động (phải viết `int(0)`).

Các bảng trên là **trước khi sửa** ngôn ngữ.

## Sửa các chỗ hay vấp rồi đo lại (cùng ngày)

**Đã sửa** (chi tiết: [docs/LANGUAGE_HABITS.md](../docs/LANGUAGE_HABITS.md)): số bước dịch bit kiểu nguyên bất kỳ,
`x: u32 = 0`, `a if c else b`, `~x`, hàm phụ nhận `t: index`, báo lỗi rõ hơn cho danh sách và trộn kiểu; tài liệu
ngôn ngữ đưa cho model được bổ sung tương ứng.

**Cách đo lại.** Thêm 16 bài mới (`bench/llm_compare_heldout.py`), soạn **trước khi sửa** trình dịch, để kết quả
không chỉ khớp với bộ bài đã gợi ra cách sửa. Bản cũ được chụp lại (thư mục `synbit/`, thư viện Rust, tài liệu)
và đo trên bộ mới; bản mới đo trên cả hai bộ. Mỗi cấu hình 3 lượt như trước.

Đúng ngay lần đầu, trên 48 (trong ngoặc: sau khi cho sửa):

| Bộ bài | Model | Cấu hình | Trước | Sau | CUDA |
|---|---|---|---|---|---|
| Mới | Sonnet 5.5 | synbit-doc | 47 (48) | **48** (48) | 48 |
| Mới | Haiku 5.5 | synbit-doc | 38 (48) | **48** (48) | 48 |
| Mới | Sonnet 5.5 | synbit | 34 (48) | 36 (48) | 48 |
| Mới | Haiku 5.5 | synbit | 28 (45) | 39 (48) | 48 |
| Cũ | Sonnet 5.5 | synbit-doc | 46 (48) | 47 (48) | 48 |
| Cũ | Haiku 5.5 | synbit-doc | 42 (47) | 46 (48) | 48 |
| Cũ | Sonnet 5.5 | synbit | 34 (48) | 41 (48) | 48 |
| Cũ | Haiku 5.5 | synbit | 21 (44) | 26 (47) | 48 |

- Chạy lại nguyên văn 77 câu trả lời từng hỏng trên bản mới (không gọi model): 39 câu nay đúng.
- Không có tài liệu, SynBit vẫn kém CUDA rõ rệt. Lỗi còn lại nhiều nhất: trộn `i32`/`u32` (biến gán số trần là
  `i32`), danh sách trong kernel (bộ cũ), trả `u32` trong hàm khai `-> i32`. Hoán đổi `x, y = y, x % y`
  (bài `lcm_wrap`, bộ mới) từng hỏng 3/3 lần cả trước lẫn sau; đã hỗ trợ, xem lượt đo bổ sung bên dưới.
- Số "sau" gộp tác dụng của trình dịch và tài liệu mới; không tách riêng.
- Bộ bài mới do cùng người soạn, đã biết các loại lỗi cũ, nên chưa phải kiểm chứng độc lập.

**Lượt đo bổ sung sau khi hỗ trợ gán nhiều biến** (`a, b = b, a % b`, `a[i], a[j] = a[j], a[i]`; bộ mới, thư mục
`heldout-swap`, cùng quy trình; đúng ngay /48, trong ngoặc: sau khi cho sửa):

| Model | Cấu hình | Trước hỗ trợ | Sau hỗ trợ |
|---|---|---|---|
| Sonnet 5.5 | synbit-doc | 48 (48) | 48 (48) |
| Haiku 5.5 | synbit-doc | 48 (48) | 42 (48) |
| Sonnet 5.5 | synbit | 36 (48) | 39 (48) |
| Haiku 5.5 | synbit | 39 (48) | 39 (47) |

- `lcm_wrap` (bài cần hoán đổi) hết hỏng ở Sonnet không tài liệu (3 → 0 lần) và không còn trong danh sách bài hỏng
  của Haiku; không câu trả lời nào bị từ chối vì phép gán nhiều biến.
- Haiku có tài liệu giảm 48 → 42 do các bài khác (`gray_decode`, `weekday`, `group_totals`, `nearest`,
  `rotl_and_count`, `digit_sum_base`, mỗi bài 1 lần), không liên quan phép gán; model không cố định được seed nên
  chênh vài bài giữa hai lượt là nhiễu, không phải tác dụng của thay đổi.
- Ngữ nghĩa của phép gán (so Python và CPU/CUDA/Vulkan): `tests/test_python_habits.py`.

Kết quả từng lượt: `results/llm_compare/heldout-before`, `heldout-after`, `heldout-swap`, `dev-after` (tổng hợp cùng tên `.json`).

```powershell
$env:SYNBIT_SOURCE = "<bản chụp cũ>"   # bỏ dòng này để đo bản hiện tại
.venv-duel\Scripts\python bench\llm_compare.py run --suite heldout --out results\llm_compare\heldout-before --targets synbit-doc synbit cuda
```

## Giới hạn

- 16 bài mỗi bộ do người đo tự soạn, chỉ một kernel; chưa đo bài nhiều bước hay tốc độ của mã AI viết.
- Chỉ hai model cùng một hãng; không cố định được seed của model.
- Không so ngang về tài liệu: `synbit-doc` có mô tả, ba công cụ kia thì không.
- CUDA, Warp, Taichi đọc/ghi lố mảng có thể không bị phát hiện nếu kết quả vẫn đúng; SynBit luôn báo lỗi.

## Chạy lại

```powershell
.venv-duel\Scripts\python bench\llm_compare.py selfcheck
.venv-duel\Scripts\python bench\llm_compare.py run --runs 3   # bỏ qua cấu hình đã có file
.venv-duel\Scripts\python bench\llm_compare.py report
```

Đáp án và lỗi từng bài: `results/llm_compare/`; bảng tổng: `results/llm_compare.json`. Mã do model sinh chạy thẳng
trên máy (tiến trình riêng, không có hộp cách ly).
