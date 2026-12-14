# Lớp mảng kiểu NumPy (synbit/array.py): số đo

Cách đo: `PYTHONPATH=. .venv\Scripts\python.exe bench/array_bench.py 7` (số thô của lần cuối:
`results/array_bench.json`). Máy: RTX 4070, driver 610.88, Windows 11, Python 3.14.5, NumPy 2.5.5.
`f32` ngẫu nhiên chuẩn, seed 2026, `verify=False`, thời gian tính tới khi giá trị về Python, lần chạy
đầu bị bỏ, mỗi ô là trung vị 7 lần. Khoảng số là của 2 lần chạy khoảng 10:15 ngày 2026-12-13, trên mã
để kết quả nằm lại trên card (`Session.run` với `verify=False, stats=False`).

**Lưu ý độ tin cậy:** nhiều việc khác đang chạy trên máy. Riêng NumPy cùng một phép đã lệch 4 lần trong
vòng một phút, và `synbit/agent.py` còn được sửa trong lúc đo. Chỉ tin các khác biệt rất lớn; cần đo
lại khi máy rảnh và mã đã ổn định.

**Lỗi bài đo đã sửa:** dòng "tạo cả mảng" trước gọi `eval()`. Từ khi kết quả nằm lại trên card,
`eval()` không tải về nữa nên không so được với NumPy; nay dùng `to_numpy()`.

## n = 16.777.216 (ms)

| Phép | NumPy | CUDA | Vulkan | CUDA so NumPy |
| --- | --- | --- | --- | --- |
| `where(x > 0, x*2+1, 0).sum()` | 449–466 | 26–45 | 46–62 | nhanh hơn 10–17 lần |
| 20 phép nối tiếp rồi `sum` | 2443–2973 | 32–35 | 54–67 | nhanh hơn 70–90 lần |
| tạo cả mảng, tải về Python | 446–504 | 330–334 | 206–236 | nhanh hơn 1,3–1,5 lần |
| `dot(x, y)` | 58–65 | 24–72 | 48–94 | chưa phân thắng bại |

Đo riêng dòng tạo cả mảng, NumPy và CUDA xen kẽ (đã kiểm hai bên trùng từng bit): NumPy 113 / CUDA 52 ms
lúc máy nhẹ, 447 / 146 ms lúc máy nặng, tức card nhanh hơn 2–3 lần.

## n = 1.048.576 (ms)

| Phép | NumPy | CUDA | Vulkan |
| --- | --- | --- | --- |
| `where(...).sum()` | 7–32 | 2–11 | 38–46 |
| 20 phép nối tiếp rồi `sum` | 39–187 | 3–12 | 35–37 |
| tạo cả mảng, tải về Python | 7–49 | 5–20 | 18–22 |
| `dot` | 0,1–10 | 1,6–9 | 41–43 |

Một lần chạy lúc khoảng 09:45 cho Vulkan 2,4–3,3 ms ở các phép ra một số; chưa rõ vì sao sau đó chậm hơn.

## n = 65.536 (ms)

NumPy 0,00–0,44; CUDA 0,4–28; Vulkan 0,6–72. **NumPy thắng mọi phép.**

## Kết luận

- Mảng lớn: card hơn rõ, nhất là phép dài kết thúc bằng một số.
- Mảng nhỏ và `dot` cỡ vừa: NumPy vẫn hơn hoặc ngang.
- Số đo sáng cùng ngày, trước khi kết quả nằm lại trên card (16 triệu, CUDA): `where+sum` 109–112,
  20 phép 68–86, `dot` 95–108 ms. Trước nữa, khi còn tính thống kê: 436–478, 569, 366–623 ms.
- `backend="cpu"` là trình thông dịch kernel: chỉ để kiểm tra (n = 65.536 đã mất 20–60 ms).

## Gộp nhiều mảng nhỏ và chạy song song nhiều luồng (13/12/2026)

- **Gộp nhiều mảng nhỏ (`sb.eval`):** 6 biểu thức trên mảng `n = 4.096` `f32` (CUDA, `verify=False`, trung vị 9 lần): chạy rời từng `.eval()` mất `1,73 ms` (lặp) / `1,93 ms` (tham số mới), gộp bằng `sb.eval(*arrs)` còn `0,41 ms` / `0,74 ms` (nhanh hơn **2,6–4,2 lần**).
- **Nhiều luồng song song (`per_thread=True`):** 4 luồng cùng tính chuỗi 4 phép và `sum` trên `n = 200.000` `i32` (CUDA, `verify=False`, trung bình 5 lượt): dùng chung một `Context` mất `78,8 ms`, bật `per_thread=True` (mỗi luồng một `Session` và hàng lệnh CUDA riêng) còn `18,7 ms` (nhanh hơn **4,2 lần**).
- **Lần đo chuẩn mới (`bench/array_bench.py 5`, Python 3.14.5, NumPy 2.5.4):** ở `n = 1.048.576`, `where+sum` đạt CUDA `3,05 ms`, Vulkan `2,03 ms` (NumPy `6,02 ms`); chuỗi 20 phép đạt CUDA `2,41 ms`, Vulkan `2,86 ms` (NumPy `30,16 ms`). Ở `n = 16.777.216`, chuỗi 20 phép đạt CUDA `27,67 ms`, Vulkan `23,01 ms` (NumPy `1908,99 ms`). Ở `n = 65.536`, `filter_array` còn `0,24 ms` (CUDA) và `cpu` còn `1,59–7,55 ms`.
- **Nhiều card (`devices=[...]` / `"all"`):** máy chỉ có **1 card** (RTX 4070) nên chưa đo được tăng tốc nhiều card vật lý; đã kiểm tra trên cả 3 backend bằng hai phiên song song (`devices=[0, 0]`) khớp từng bit với một card.

## Chưa làm

- Đo tăng tốc nhiều card trên máy có từ 2 card trở lên.
- Chưa so với Numba, CuPy hay PyTorch.
