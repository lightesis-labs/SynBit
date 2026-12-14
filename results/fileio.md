# Đường đọc tệp tốc độ cao: ổ đĩa → bộ nhớ card (2026-12-12)

Mã: `synbit/fileio.py` (`FileReader`). Kiểm thử: `tests/test_fileio.py` (4 bài, đạt). Đo: `python bench/fileio_bench.py --dirs <thư mục trên từng ổ>` → [fileio.json](fileio.json).

RTX 4070 (driver 610.88), Windows 11, tệp 1 GB, trung vị 3 lần, nội dung trên card được so khớp từng byte với tệp. **Máy đang bận** (CPU 20–52%), số dao động.

GB/s:

| Cách đọc | C: (SSD Samsung) | H: (SSD WD) | D: (ổ quay) |
| --- | --- | --- | --- |
| Python thường (đọc hết rồi chép), tệp đã nằm trong bộ đệm Windows | 0,38 | 0,53 | 1,4 |
| `FileReader`, qua bộ đệm Windows (`direct=False`) | 2,1 | 4,6 | 3,9 |
| `FileReader`, đọc thẳng từ ổ (mặc định) | 2,6 | 3,1 | 0,14 |
| — 1 luồng | 2,0 | 2,5 | 0,16 |
| — 8 luồng | 3,6 | 3,5 | 0,14 |
| — khối 1 MB | 3,1 | 3,3 | 0,12 |
| `chunks()` từng phần 256 MB | 3,0 | 3,2 | 0,15 |

- So cùng điều kiện (tệp đã trong bộ đệm): nhanh hơn Python thường khoảng 3–9 lần.
- Đọc thẳng từ ổ là tốc độ thật của ổ, không so được với dòng Python (đọc từ RAM). So với đọc ổ rồi mới chép (0,9–1,1 GB/s trên SSD, [bandwidth.md](bandwidth.md)): nhanh hơn khoảng 3 lần.
- **Khi nào đổi mặc định:** tệp đọc đi đọc lại, nhất là trên ổ quay, nên dùng `direct=False` (3,9 so với 0,14).
- Chưa đo: đọc qua bộ đệm khi tệp chưa nằm sẵn trong đó; chạy kernel nặng chồng lên lúc đọc; Linux (nhánh `O_DIRECT` chưa chạy thử); GPUDirect Storage.

## Cách dùng

```python
from synbit.fileio import FileReader
with FileReader(gpu) as reader:
    data, nbytes = reader.load(path)                      # cả tệp hoặc một đoạn
    for part, nbytes in reader.chunks(path, 256 << 20):   # tệp lớn hơn bộ nhớ card
        ...  # chạy trên `part`; phần kế tiếp được đọc cùng lúc
```

Byte chép nguyên như trên đĩa (không giải mã); dùng được thẳng làm mảng `i32s`/`u32s`/`f32s`.
