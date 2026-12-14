# Hướng dẫn cho AI viết mã: dùng SynBit trong dự án

Tệp này dành cho trợ lý viết mã (Claude Code, Codex, Gemini...). Đọc hết trước khi dùng SynBit. SynBit là dự án đang nghiên cứu.

## 1. Khi nào dùng

Dùng khi có **cùng một phép tính lặp trên rất nhiều phần tử** độc lập với nhau, dữ liệu từ vài chục nghìn phần tử trở lên. Không dùng cho dữ liệu nhỏ, bước sau phải chờ bước trước, chuỗi, đệ quy, số 64 bit. Khi không chắc, đo cả bản NumPy.

## 2. Cài và kiểm tra

SynBit chưa có trên PyPI. Cài từ mã nguồn (cần Rust):

```powershell
git clone https://github.com/lightesis-labs/SynBit.git
pip install "./SynBit[mcp]"
synbit doctor      # máy này chạy được bằng CPU, card NVIDIA hay Vulkan
synbit guide       # luật đầy đủ của ngôn ngữ hàm: PHẢI đọc trước khi viết hàm
```

## 3. Ba cách dùng

| Cần gì | Dùng |
|---|---|
| Trợ lý tự tính trong lúc làm việc | Cổng MCP: `{"mcpServers": {"synbit": {"command": "synbit", "args": ["mcp"]}}}` |
| Chạy thử một hàm | `synbit run tep.py 1,2,3 2.0 0.5 --json` (đối số theo thứ tự tham số) |
| Đưa vào mã Python của dự án | Thư viện, xem dưới. TypeScript/JavaScript: [NODE.md](NODE.md) |

## 4. Mẫu dùng trong Python

```python
import numpy as np
import synbit

SRC = '''
def scale(i: index, x: f32s, a: f32) -> f32:
    return x[i] * a + 1.0
'''
p = synbit.compile_source(SRC)          # dịch một lần, dùng lại nhiều lần
x = np.arange(1000, dtype=np.float32)
raw = synbit.run(p, len(x), scalars=[2.0], arrays=[x.view(np.uint32)], backend="cpu")
out = raw.view(np.float32)
assert np.array_equal(out, x * 2.0 + 1.0)
```

`backend` là `"cpu"`, `"gpu"` (card NVIDIA), `"vulkan"` hoặc `"auto"`; mặc định là `"gpu"`, nên máy không có card NVIDIA phải ghi rõ.

Cộng dồn, lọc, sắp xếp, gom nhóm, ghép bảng đã có sẵn ([BLOCKS.md](BLOCKS.md)); đừng viết lại.

## 5. Lỗi hay gặp

- `synbit.run` chỉ nhận mảng `uint32`: dùng `.view(np.uint32)` cho `float32`, `int32`; kết quả cũng phải `.view` lại.
- `range` chỉ nhận bước là số cố định; bước thay đổi thì dùng `while`.
- Nhiều luồng cộng vào cùng một ô phải dùng `atomic_add` (chỉ số nguyên). `+=` thường ra sai mà không báo.
- Một biến một kiểu. Số nguyên mới là `i32`; muốn `u32` thì ghi `x: u32 = 0`. Số thực viết `0.0`.
- Không sửa mảng đang đọc trong bước lặp: đọc bản cũ, trả bản mới.
- Đếm bit 1 dùng `popcount(x)`; tích vô hướng 4 số 8 bit có dấu nén trong một từ dùng `dot4(a, b)` (nhanh hơn tự tách byte). Cả hai nhận `i32`/`u32`, trả `i32`.

## 6. Bắt buộc trước khi báo xong

1. Giữ một bản Python thường làm chuẩn và so kết quả, gồm cả cỡ 0, 1, 31, 33.
2. Đo trên dữ liệu cỡ thật, so với NumPy; nếu không nhanh hơn thì bỏ.

Thiết kế lại thuật toán tuần tự: [THIET_KE_THUAT_TOAN.md](THIET_KE_THUAT_TOAN.md).

## 7. Đoạn dán vào tệp hướng dẫn của dự án (AGENTS.md, CLAUDE.md)

```text
Khi cần tăng tốc phép tính lặp trên nhiều dữ liệu, xem xét SynBit.
Đọc docs/CHO_AI_CODING.md của SynBit và chạy `synbit guide` trước khi viết.
Luôn đối chiếu kết quả với bản Python thường và đo so với NumPy.
```
