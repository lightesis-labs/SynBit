"""Chọn các giá trị lớn nhất trong mảng số: trên CPU (NumPy) hoặc trên card (ref/cpu/gpu/vulkan).

Đường card chọn theo cơ số (radix select): 4 lượt đếm chữ số 8 bit tìm ngưỡng, rồi gom các phần tử
tới ngưỡng, và CPU chỉ chọn lại trong tập nhỏ đó. Không ghi cả mảng như sắp xếp."""

import operator

import numpy as np


def _top_k_host(values, k):
    """Trả k giá trị lớn nhất theo thứ tự giảm dần, giữ nguyên mảng đầu vào.

    Giữ các giá trị trùng. Với số thực, NaN đứng đầu như khi đảo kết quả
    của numpy.sort. Kiểu số và số phần tử của đầu ra được giữ đúng theo yêu cầu.
    """
    array = np.asarray(values)
    k = operator.index(k)
    if array.ndim != 1 or array.dtype.kind not in "iuf":
        raise ValueError("top_k cần mảng một chiều gồm số nguyên hoặc số thực")
    if not 0 <= k <= array.size:
        raise ValueError("k phải nằm trong khoảng từ 0 đến độ dài mảng")
    if k == 0:
        return np.empty(0, dtype=array.dtype)
    if k == 1 and array.dtype.kind != "f":
        return np.array([array.max()], dtype=array.dtype)
    if k == array.size:
        return np.sort(array)[::-1]

    boundary = array.size - k
    # Chỉ sắp xếp phần đã chọn. Mảng trả về không giữ bộ nhớ của cả bản sao.
    selected = np.partition(array, boundary)[boundary:]
    return np.sort(selected)[::-1]


# ---- đường card ----------------------------------------------------------------------------
# Khoá u32 có thứ tự không dấu ngược với thứ tự số: khoá nhỏ nhất ứng với giá trị lớn nhất.
# Số thực: NaN đứng đầu (khoá 0) như đường CPU, -0.0 bằng 0.0.
_KEY_SOURCE = {
    "u32": "def key(t: index, a: u32s) -> u32:\n    return a[t] ^ u32(4294967295)\n",
    "i32": "def key(t: index, a: u32s) -> u32:\n    return a[t] ^ u32(2147483648) ^ u32(4294967295)\n",
    "f32": """def key(t: index, a: u32s) -> u32:
    x = a[t]
    if (x & u32(2147483647)) > u32(2139095040):
        return u32(0)
    if x == u32(2147483648):
        x = u32(0)
    if (x >> u32(31)) != u32(0):
        return x
    return (x ^ u32(2147483648)) ^ u32(4294967295)
""",
}

# hist[d * blocks + t]: số phần tử khối t có chữ số d và khớp tiền tố; chỉ luồng t ghi hàng của nó
_COUNT = """def count_digits(t: index, k: u32s, hist: u32s, mask: u32, prefix: u32, shift: u32, block: i32, blocks: i32) -> None:
    d = 0
    while d < 256:
        hist[d * blocks + t] = u32(0)
        d = d + 1
    j = t * block
    end = min(j + block, len(k))
    while j < end:
        key = k[j]
        if (key & mask) == prefix:
            c = i32((key >> shift) & u32(255)) * blocks + t
            hist[c] = hist[c] + u32(1)
        j = j + 1
"""

_DIGIT_TOTAL = """def digit_total(t: index, hist: u32s, blocks: i32) -> u32:
    s = u32(0)
    j = 0
    while j < blocks:
        s = s + hist[t * blocks + j]
        j = j + 1
    return s
"""

_COUNT_LE = """def count_le(t: index, k: u32s, cnt: u32s, limit: u32, block: i32) -> None:
    j = t * block
    end = min(j + block, len(k))
    c = u32(0)
    while j < end:
        if k[j] <= limit:
            c = c + u32(1)
        j = j + 1
    cnt[t] = c
"""

_GATHER_LE = """def gather_le(t: index, k: u32s, a: u32s, off: u32s, out: u32s, limit: u32, block: i32) -> None:
    j = t * block
    end = min(j + block, len(k))
    to = i32(off[t])
    while j < end:
        if k[j] <= limit:
            out[to] = a[j]
            to = to + 1
        j = j + 1
"""

_BLOCK_RANGE = (128, 4096)


def _read(work, words, size):
    if not work.device:
        return np.asarray(words[:size])
    work.device.check()
    return np.asarray(work.device.download(words.buffer, size))


def _top_k_card(values, k, backend):
    from . import tables
    from .blocks import DTYPES

    with tables._Work(backend) as work:
        kind, column = work.column(values)
        n = column.size
        keys = work.launch(_KEY_SOURCE[kind], n, [], [column])
        block = min(max(n >> 12, _BLOCK_RANGE[0]), _BLOCK_RANGE[1])
        blocks = -(-n // block)
        hist, unused = work.words(256 * blocks), work.words(blocks)
        mask = prefix = below = 0
        for shift in (24, 16, 8, 0):
            work.launch(_COUNT, blocks, [mask, prefix, shift, block, blocks], [keys, hist], unused)
            totals = _read(work, work.launch(_DIGIT_TOTAL, 256, [blocks], [hist]), 256)
            running = np.cumsum(totals.astype(np.int64))
            digit = int(np.searchsorted(running, k - below, side="left"))
            below += int(running[digit] - totals[digit])
            mask |= 0xFF << shift
            prefix |= digit << shift
            total_at_digit = int(totals[digit])
        limit = prefix
        kept = below + total_at_digit            # phần tử có khoá <= ngưỡng
        count = work.words(blocks)
        work.launch(_COUNT_LE, blocks, [limit, block], [keys, count], unused)
        offsets = work.scanner(count, inclusive=False)()
        chosen = work.words(kept)
        work.launch(_GATHER_LE, blocks, [limit, block], [keys, column, offsets, chosen], unused)
        candidates = _read(work, chosen, kept)
    return _top_k_host(np.ascontiguousarray(candidates).view(DTYPES[kind]), k)


def top_k(values, k, backend=None):
    """Trả k giá trị lớn nhất theo thứ tự giảm dần (mảng NumPy), giữ nguyên đầu vào.

    backend None hoặc "numpy": tính trên CPU bằng NumPy. "ref", "cpu", "gpu", "vulkan": chạy nhân
    Synbit; đầu vào có thể là mảng NumPy hoặc DeviceArray đã ở trên card. Đầu vào nhỏ trên card
    (dưới tables.HOST_ROWS["top_k:<backend>"]) vẫn tính bằng NumPy vì chi phí mỗi lần chạy lớn hơn
    lợi ích; ngưỡng này riêng, đo bằng `python -m synbit.calibrate`.
    Kết quả giống nhau mọi đường (kể cả NaN đứng đầu và giá trị trùng).
    """
    from .blocks import DeviceArray
    if backend is None and isinstance(values, DeviceArray):
        backend = values.backend
    if backend in (None, "numpy"):
        return _top_k_host(values, k)
    if isinstance(values, DeviceArray):
        size, dtype = len(values), values.dtype
    else:
        array = np.asarray(values)
        size, dtype = array.size, array.dtype
    from . import tables
    from .calibrate import limit_key
    k = operator.index(k)
    small = size <= tables.HOST_ROWS.get(limit_key("top_k", backend), tables.HOST_ROWS.get(backend, 0))
    if small or k in (0, size) or size == 0 or (
            not isinstance(values, DeviceArray) and array.dtype.kind not in "iuf"):
        return _top_k_host(values.get() if isinstance(values, DeviceArray) else values, k)
    if not 0 <= k <= size:
        raise ValueError("k phải nằm trong khoảng từ 0 đến độ dài mảng")
    return _top_k_card(values, k, backend)
