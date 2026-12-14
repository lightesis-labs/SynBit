"""The algorithms, written in the Python subset an AI can produce directly.
synbit.compiler turns each function into a bitmap program."""
# ruff: noqa
from __future__ import annotations


# ---- tier 1: pure computation -------------------------------------------
def mandelbrot(i: index, width: i32, x0: f32, y0: f32, step_x: f32, step_y: f32, limit: i32) -> i32:
    cx = x0 + f32(i % width) * step_x
    cy = y0 + f32(i // width) * step_y
    x = 0.0
    y = 0.0
    n = 0
    while n < limit and x * x + y * y <= 4.0:
        nx = x * x - y * y + cx
        y = 2.0 * x * y + cy
        x = nx
        n += 1
    return n


# ---- tier 2: search (reads memory) ----------------------------------------
def scan(t: index, data: i32s, target: i32, stride: i32) -> i32:
    j = t
    while j < len(data):
        if data[j] == target:
            return j
        j += stride
    return -1


def lookup(q: index, data: i32s, queries: i32s) -> i32:
    target = queries[q]
    lo = 0
    hi = len(data)
    while lo < hi:
        mid = (lo + hi) >> 1
        if data[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo


# ---- tier 3: radix sort (writes memory, several synchronised steps) -----
def histogram(t: index, src: u32s, hist: u32s, shift: u32, block: i32, blocks: i32) -> None:
    d = 0
    while d < 16:
        hist[d * blocks + t] = 0
        d += 1
    j = t * block
    end = j + block
    if end > len(src):
        end = len(src)
    while j < end:
        d = i32((src[j] >> shift) & 15)
        hist[d * blocks + t] += 1
        j += 1


def chunk_sum(c: index, hist: u32s, sums: u32s, size: i32) -> None:
    j = c * size
    end = j + size
    if end > len(hist):
        end = len(hist)
    s = u32(0)
    while j < end:
        s += hist[j]
        j += 1
    sums[c] = s


def prefix(t: index, sums: u32s) -> None:
    total = u32(0)
    k = 0
    while k < len(sums):
        v = sums[k]
        sums[k] = total
        total += v
        k += 1


def offsets(c: index, hist: u32s, sums: u32s, size: i32) -> None:
    j = c * size
    end = j + size
    if end > len(hist):
        end = len(hist)
    s = sums[c]
    while j < end:
        v = hist[j]
        hist[j] = s
        s += v
        j += 1


def scatter(t: index, src: u32s, dst: u32s, hist: u32s, shift: u32, block: i32, blocks: i32) -> None:
    j = t * block
    end = j + block
    if end > len(src):
        end = len(src)
    while j < end:
        v = src[j]
        d = i32((v >> shift) & 15)
        at = hist[d * blocks + t]
        dst[at] = v
        hist[d * blocks + t] = at + 1
        j += 1


# ---- hard search: N-queens backtracking -----------------------------------
def nqueens(t: index, n: i32, split: i32) -> u32:
    """Ways to place n queens (n <= 16). Thread t fixes the first `split` rows
    from its base-n digits, then searches the rest. The chosen column of each
    later row is kept in 4 bits of hi:lo, so no stack memory is needed."""
    cols = u32(0)
    d1 = u32(0)
    d2 = u32(0)
    code = t
    row = 0
    while row < split:
        c = code % n
        code //= n
        bit = u32(1) << u32(c)
        if (cols | d1 | (d2 >> 16)) & bit != u32(0):
            return u32(0)
        cols |= bit
        d1 = (d1 | bit) << 1
        d2 = (d2 | (bit << 16)) >> 1
        row += 1
    lo = u32(0)
    hi = u32(0)
    found = u32(0)
    c = 0
    while 1:
        if c < n:
            bit = u32(1) << u32(c)
            if (cols | d1 | (d2 >> 16)) & bit == u32(0):
                if row == n - 1:
                    found += u32(1)
                else:
                    cols |= bit
                    d1 = (d1 | bit) << 1
                    d2 = (d2 | (bit << 16)) >> 1
                    hi = (hi << 4) | (lo >> 28)
                    lo = (lo << 4) | u32(c)
                    row += 1
                    c = -1
            c += 1
        else:
            if row == split:
                break
            c = i32(lo & u32(15))
            lo = (lo >> 4) | (hi << 28)
            hi = hi >> 4
            bit = u32(1) << u32(c)
            d1 = (d1 >> 1) ^ bit
            d2 = (d2 << 1) ^ (bit << 16)
            cols ^= bit
            row -= 1
            c += 1
    return found


ALL = [mandelbrot, scan, lookup, nqueens, histogram, chunk_sum, prefix, offsets, scatter]
SORT_KERNELS = ["histogram", "chunk_sum", "prefix", "offsets", "scatter"]
SORT_BLOCK, SUM_CHUNK = 128, 1024


def radix_sort(launch, keys, tmp, hist, sums, n):
    """Order of the steps. `launch(name, threads, scalars, arrays)` runs one of them;
    arrays are (buffer, length). After 8 passes the result is back in `keys`."""
    blocks = (n + SORT_BLOCK - 1) // SORT_BLOCK
    n_hist = 16 * blocks
    n_sums = (n_hist + SUM_CHUNK - 1) // SUM_CHUNK
    src, dst = keys, tmp
    for shift in range(0, 32, 4):
        launch("histogram", blocks, (shift, SORT_BLOCK, blocks), [(src, n), (hist, n_hist)])
        launch("chunk_sum", n_sums, (SUM_CHUNK,), [(hist, n_hist), (sums, n_sums)])
        launch("prefix", 1, (), [(sums, n_sums)])
        launch("offsets", n_sums, (SUM_CHUNK,), [(hist, n_hist), (sums, n_sums)])
        launch("scatter", blocks, (shift, SORT_BLOCK, blocks), [(src, n), (dst, n), (hist, n_hist)])
        src, dst = dst, src
