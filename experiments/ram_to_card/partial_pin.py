"""Chép một vùng RAM chỉ được ghim MỘT PHẦN thì driver làm gì?

Xảy ra khi một luồng đang ghim mảng a còn luồng khác chép mảng b nằm sát a (chung một trang nhớ).
Chạy: .venv\\Scripts\\python experiments\\ram_to_card\\partial_pin.py
"""
import ctypes as C
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from synbit.cuda import Gpu  # noqa: E402

MB = 1 << 20
gpu = Gpu()
cu = gpu.cu
cu.cuCtxPushCurrent_v2(gpu.context) if hasattr(gpu, "context") else None
block = np.arange(16 * MB, dtype=np.uint32)  # 64 MB
base = block.ctypes.data
device = gpu.alloc(block.nbytes)
pointer = getattr(device, "ptr", None)
pointer = pointer if isinstance(pointer, C.c_uint64) else C.c_uint64(pointer)


def copies(label, offset, size):
    host = C.c_void_p(base + offset)
    up = cu.cuMemcpyHtoD_v2(pointer, host, C.c_size_t(size))
    down = cu.cuMemcpyDtoH_v2(host, pointer, C.c_size_t(size))
    print(f"{label:44s} lên={up} về={down}  (0 = được)")


# pin [4 MB, 36 MB)
start, length = 4 * MB, 32 * MB
code = cu.cuMemHostRegister_v2(C.c_void_p(base + start), C.c_size_t(length), 0)
print("ghim:", code)
copies("nằm trọn trong phần ghim", 8 * MB, 4 * MB)
copies("bắt đầu trước, kết thúc trong phần ghim", 0, 8 * MB)
copies("bắt đầu trong, kết thúc sau phần ghim", 32 * MB, 8 * MB)
copies("trùm cả phần ghim", 0, 48 * MB)
copies("ngay sau phần ghim, chung trang", start + length, 4 * MB)
copies("ngay sau phần ghim, lệch 64 byte vào trong", start + length - 64, 4 * MB)
cu.cuMemHostUnregister(C.c_void_p(base + start))
assert np.array_equal(block[:4 * MB // 4], np.arange(MB, dtype=np.uint32))
