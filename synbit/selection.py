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

# Như gather_le nhưng ghi thêm vị trí gốc của từng phần tử được giữ (để trả chỉ số, không chỉ giá trị)
_GATHER_LE_INDEX = """def gather_le_index(t: index, k: u32s, off: u32s, out_key: u32s, out_pos: u32s, limit: u32, block: i32) -> None:
    j = t * block
    end = min(j + block, len(k))
    to = i32(off[t])
    while j < end:
        if k[j] <= limit:
            out_key[to] = k[j]
            out_pos[to] = u32(j)
            to = to + 1
        j = j + 1
"""

_BLOCK_RANGE = (128, 4096)


def _read(work, words, size):
    if not work.device:
        return np.asarray(words[:size])
    work.device.check()
    return np.asarray(work.device.download(words.buffer, size))


def _card_threshold(work, keys, n, k):
    """Tìm ngưỡng khoá để có ít nhất k phần tử có khoá <= ngưỡng. Trả (ngưỡng, số phần tử, khối, số khối)."""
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
    return prefix, below + total_at_digit, block, blocks, unused


def _top_k_card(values, k, backend):
    from . import tables
    from .blocks import DTYPES

    with tables._Work(backend) as work:
        kind, column = work.column(values)
        n = column.size
        keys = work.launch(_KEY_SOURCE[kind], n, [], [column])
        limit, kept, block, blocks, unused = _card_threshold(work, keys, n, k)
        count = work.words(blocks)
        work.launch(_COUNT_LE, blocks, [limit, block], [keys, count], unused)
        offsets = work.scanner(count, inclusive=False)()
        chosen = work.words(kept)
        work.launch(_GATHER_LE, blocks, [limit, block], [keys, column, offsets, chosen], unused)
        candidates = _read(work, chosen, kept)
    return _top_k_host(np.ascontiguousarray(candidates).view(DTYPES[kind]), k)


def _sort_key(array):
    """Khoá u32 trên CPU, giống hệt _KEY_SOURCE: khoá nhỏ nhất = giá trị lớn nhất, NaN đứng đầu, -0.0 = 0.0."""
    if array.dtype.kind == "u":
        return array.astype(np.uint32) ^ np.uint32(0xFFFFFFFF)
    if array.dtype.kind == "i":
        return array.astype(np.int32).view(np.uint32) ^ np.uint32(0x80000000) ^ np.uint32(0xFFFFFFFF)
    bits = array.astype(np.float32).view(np.uint32)
    bits = np.where(bits == np.uint32(0x80000000), np.uint32(0), bits)
    key = np.where(bits >> np.uint32(31) != 0, bits, bits ^ np.uint32(0x80000000) ^ np.uint32(0xFFFFFFFF))
    return np.where((bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000), np.uint32(0), key)


def _pick_by_key(keys, positions, k):
    """k vị trí đứng đầu theo (khoá, vị trí): giá trị lớn trước, bằng nhau thì vị trí nhỏ trước."""
    if k == 0:
        return np.empty(0, np.int64)
    if k < keys.size:   # chỉ xếp tập có khoá <= khoá thứ k, không xếp cả mảng
        keep = keys <= np.partition(keys, k - 1)[k - 1]
        keys, positions = keys[keep], positions[keep]
    order = np.lexsort((positions, keys))[:k]
    return positions[order].astype(np.int64)


def _top_k_indices_card(values, k, backend):
    from . import tables

    with tables._Work(backend) as work:
        kind, column = work.column(values)
        n = column.size
        keys = work.launch(_KEY_SOURCE[kind], n, [], [column])
        limit, kept, block, blocks, unused = _card_threshold(work, keys, n, k)
        count = work.words(blocks)
        work.launch(_COUNT_LE, blocks, [limit, block], [keys, count], unused)
        offsets = work.scanner(count, inclusive=False)()
        chosen_key, chosen_pos = work.words(kept), work.words(kept)
        work.launch(_GATHER_LE_INDEX, blocks, [limit, block], [keys, offsets, chosen_key, chosen_pos], unused)
        candidate_keys = np.ascontiguousarray(_read(work, chosen_key, kept))
        candidate_pos = np.ascontiguousarray(_read(work, chosen_pos, kept))
    return _pick_by_key(candidate_keys, candidate_pos, k)


# ---- nhiều hàng (nhiều truy vấn) trong một lượt chọn ---------------------------------------
# Luồng t xử lý khối b = t % blocks của hàng r = t // blocks; mỗi hàng có tiền tố/ngưỡng riêng (prefix[r], limit[r]).
# hist[(r * 256 + d) * blocks + b]; _DIGIT_TOTAL dùng lại được với Q * 256 luồng. Vị trí ghi ra tính trong hàng.
_ROWS_COUNT = """def count_digits_rows(t: index, k: u32s, hist: u32s, prefix: u32s, mask: u32, shift: u32, block: i32, blocks: i32, n: i32) -> None:
    r = t // blocks
    b = t - r * blocks
    d = 0
    while d < 256:
        hist[(r * 256 + d) * blocks + b] = u32(0)
        d = d + 1
    j = r * n + b * block
    end = min(j + block, (r + 1) * n)
    while j < end:
        key = k[j]
        if (key & mask) == prefix[r]:
            c = (r * 256 + i32((key >> shift) & u32(255))) * blocks + b
            hist[c] = hist[c] + u32(1)
        j = j + 1
"""

_ROWS_COUNT_LE = """def count_le_rows(t: index, k: u32s, cnt: u32s, limit: u32s, block: i32, blocks: i32, n: i32) -> None:
    r = t // blocks
    b = t - r * blocks
    j = r * n + b * block
    end = min(j + block, (r + 1) * n)
    c = u32(0)
    while j < end:
        if k[j] <= limit[r]:
            c = c + u32(1)
        j = j + 1
    cnt[t] = c
"""

_ROWS_GATHER = """def gather_rows(t: index, k: u32s, off: u32s, out_key: u32s, out_pos: u32s, limit: u32s, block: i32, blocks: i32, n: i32) -> None:
    r = t // blocks
    b = t - r * blocks
    base = r * n
    j = base + b * block
    end = min(j + block, base + n)
    to = i32(off[t])
    while j < end:
        if k[j] <= limit[r]:
            out_key[to] = k[j]
            out_pos[to] = u32(j - base)
            to = to + 1
        j = j + 1
"""


def _top_k_indices_rows_card(values, rows, n, k, backend):
    """Vị trí k giá trị lớn nhất của từng hàng, bốn lượt đếm và một lượt gom chung cho mọi hàng.

    values: rows * n phần tử, hàng nối hàng (mảng NumPy một chiều hoặc DeviceArray)."""
    from . import tables

    with tables._Work(backend) as work:
        kind, column = work.column(values)
        keys = work.launch(_KEY_SOURCE[kind], rows * n, [], [column])
        block = min(max(n >> 10, _BLOCK_RANGE[0]), _BLOCK_RANGE[1])
        blocks = -(-n // block)
        hist, unused = work.words(rows * 256 * blocks), work.words(rows * blocks)
        mask = 0
        prefix = np.zeros(rows, np.uint32)
        below = np.zeros(rows, np.int64)
        at_digit = np.zeros(rows, np.int64)
        for shift in (24, 16, 8, 0):
            _, prefix_card = work.column(prefix)
            work.launch(_ROWS_COUNT, rows * blocks, [mask, shift, block, blocks, n], [keys, hist, prefix_card], unused)
            totals = _read(work, work.launch(_DIGIT_TOTAL, rows * 256, [blocks], [hist]), rows * 256).reshape(rows, 256)
            for r in range(rows):
                running = np.cumsum(totals[r].astype(np.int64))
                digit = int(np.searchsorted(running, k - below[r], side="left"))
                below[r] += int(running[digit] - totals[r][digit])
                at_digit[r] = int(totals[r][digit])
                prefix[r] |= np.uint32(digit << shift)
            mask |= 0xFF << shift
        _, limit_card = work.column(prefix)
        kept = below + at_digit
        count = work.words(rows * blocks)
        work.launch(_ROWS_COUNT_LE, rows * blocks, [block, blocks, n], [keys, count, limit_card], unused)
        offsets = work.scanner(count, inclusive=False)()
        total = int(kept.sum())
        chosen_key, chosen_pos = work.words(total), work.words(total)
        work.launch(_ROWS_GATHER, rows * blocks, [block, blocks, n], [keys, offsets, chosen_key, chosen_pos, limit_card], unused)
        candidate_keys = np.ascontiguousarray(_read(work, chosen_key, total))
        candidate_pos = np.ascontiguousarray(_read(work, chosen_pos, total))
    ends = np.cumsum(kept)
    return np.stack([_pick_by_key(candidate_keys[end - size:end], candidate_pos[end - size:end], k)
                     for end, size in zip(ends, kept)])


def top_k_indices_rows(scores, k, backend=None, rows=None):
    """top_k_indices cho từng hàng của Q truy vấn x N điểm; trả mảng int64 (Q, k).

    scores là mảng NumPy 2 chiều, hoặc DeviceArray đã ở trên card chứa các hàng nối nhau, kèm rows=Q
    (khi đó không phải chép điểm lên card). Trên card cả Q hàng dùng chung một lượt đếm/gom, nên phí cố
    định mỗi lần gọi chia cho Q. Từng hàng giống hệt top_k_indices (cùng quy ước thứ tự, NaN, -0.0)."""
    from .blocks import DTYPES, DeviceArray
    on_card = isinstance(scores, DeviceArray)
    if on_card:
        if backend is None:
            backend = scores.backend
        rows = operator.index(rows) if rows is not None else 0
        if rows <= 0 or len(scores) % rows:
            raise ValueError("DeviceArray cần rows > 0 và độ dài chia hết cho rows")
        n, dtype = len(scores) // rows, np.dtype(DTYPES[scores.dtype])
    else:
        array = np.asarray(scores)
        if rows is not None or array.ndim != 2:
            raise ValueError("top_k_indices_rows cần mảng hai chiều, hoặc DeviceArray kèm rows")
        (rows, n), dtype = array.shape, array.dtype
    if dtype.kind not in "iuf":
        raise ValueError("top_k_indices_rows cần số nguyên hoặc số thực")
    k = operator.index(k)
    if not 0 <= k <= n:
        raise ValueError("k phải nằm trong khoảng từ 0 đến độ dài mỗi hàng")
    if backend not in (None, "numpy") and rows and n and k not in (0, n):
        from . import tables
        from .calibrate import limit_key
        small = rows * n <= tables.HOST_ROWS.get(limit_key("top_k", backend), tables.HOST_ROWS.get(backend, 0))
        if not small:
            values = scores if on_card else np.ascontiguousarray(array).reshape(-1)
            return _top_k_indices_rows_card(values, rows, n, k, backend)
    if on_card:
        array = scores.get().reshape(rows, n)
    return np.stack([top_k_indices(row, k) for row in array]) if rows else np.empty((0, k), np.int64)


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


def top_k_indices(values, k, backend=None):
    """Vị trí (int64) của k giá trị lớn nhất, giá trị lớn đứng trước, bằng nhau thì vị trí nhỏ đứng trước.

    Cùng quy ước và cùng đường chạy với top_k (NaN đứng đầu, -0.0 bằng 0.0, đầu vào nhỏ ở lại CPU), nhưng
    trả chỉ số thay vì giá trị: dùng cho tìm kiếm "id nào điểm cao nhất". Trên card chỉ chép về tập ứng viên
    nhỏ (khoảng k phần tử cộng các giá trị trùng ngưỡng), không chép cả mảng điểm."""
    from .blocks import DTYPES, DeviceArray
    if backend is None and isinstance(values, DeviceArray):
        backend = values.backend
    on_card = isinstance(values, DeviceArray)
    array = None if on_card else np.asarray(values)
    size, dtype = (len(values), DTYPES[values.dtype]) if on_card else (array.size, array.dtype)
    kind = np.dtype(dtype).kind
    k = operator.index(k)
    if kind not in "iuf" or (not on_card and array.ndim != 1):
        raise ValueError("top_k_indices cần mảng một chiều gồm số nguyên hoặc số thực")
    if not 0 <= k <= size:
        raise ValueError("k phải nằm trong khoảng từ 0 đến độ dài mảng")
    if backend not in (None, "numpy"):
        from . import tables
        from .calibrate import limit_key
        small = size <= tables.HOST_ROWS.get(limit_key("top_k", backend), tables.HOST_ROWS.get(backend, 0))
        if not small and k not in (0, size):
            return _top_k_indices_card(values, k, backend)
    host = values.get() if on_card else array
    return _pick_by_key(_sort_key(host), np.arange(size, dtype=np.uint32), k)
