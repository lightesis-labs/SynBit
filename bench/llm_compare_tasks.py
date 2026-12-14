"""16 harder one-kernel tasks, described without reference to any GPU tool.

Each task: params [(name, dtype)] where "i32s"/"u32s" are arrays and "i32"/"u32" scalars,
a data generator, a pure Python/NumPy oracle and the thread count n. result is "out"
(the kernel fills out[t]) or "array" (the last array parameter is graded after the run).
"""
import datetime

import numpy as np

SEED = 20261213
M32 = 0xFFFFFFFF


def _rng(salt):
    return np.random.default_rng(SEED + salt)


def _i32(values):
    return np.asarray(values, np.int64).astype(np.int32)


def _u32(values):
    return np.asarray(values, np.uint64).astype(np.uint32)


def _task(name, prompt, params, make, oracle, n, result="out", out="i32"):
    return {"id": name, "prompt": prompt, "params": params, "make": make, "oracle": oracle, "n": n,
            "result": result, "out": out}


def _mulhi_data():
    a, b = (_rng(s).integers(0, 1 << 32, 2000, dtype=np.uint32) for s in (1, 2))
    a[:4], b[:4] = [0, M32, M32, 65536], [M32, M32, 1, 65536]
    return [a, b], []


def _modpow_data():
    a, e, m = (_rng(s).integers(0, 1 << 32, 1000, dtype=np.uint32) for s in (3, 4, 5))
    m = np.maximum(m, 1)
    m[:4] = [1, M32, M32 - 4, 2]
    return [a, e, m], []


def _box_oracle(a):
    return _i32([int(a[max(0, t - 2):t + 3].sum()) // len(a[max(0, t - 2):t + 3]) for t in range(len(a))])


def _edit(x, y):
    s = [(x >> (2 * i)) & 3 for i in range(8)]
    r = [(y >> (2 * i)) & 3 for i in range(8)]
    row = list(range(9))
    for i in range(1, 9):
        prev, row[0] = row[0], i
        for j in range(1, 9):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (s[i - 1] != r[j - 1]))
    return row[8]


def _edit_data():
    a = _rng(6).integers(0, 1 << 16, 2000, dtype=np.uint32)
    b = _rng(7).integers(0, 1 << 16, 2000, dtype=np.uint32)
    near = np.arange(0, 2000, 3)  # similar strings, so small distances occur too
    b[near] = ((a[near] << 2) | (a[near] >> 14)) & 0xFFFF
    b[:10] = a[:10]
    return [a, b], []


def _life_oracle(g, w, h):
    board = g.reshape(h, w)
    near = sum(np.roll(np.roll(board, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dx, dy) != (0, 0))
    return _i32((near == 3) | ((board == 1) & (near == 2))).ravel()


def _run_oracle(a):
    out = np.zeros(len(a), np.int32)
    start = 0
    for i in range(1, len(a) + 1):
        if i == len(a) or a[i] != a[start]:
            out[start:i] = i - start
            start = i
    return out


def _lis_oracle(a):
    out = []
    for row in a.reshape(-1, 12):
        best = [1] * 12
        for j in range(12):
            for i in range(j):
                if row[i] < row[j]:
                    best[j] = max(best[j], best[i] + 1)
        out.append(max(best))
    return _i32(out)


def _inv_oracle(a):
    return _i32([sum(int(r[i] > r[j]) for i in range(16) for j in range(i + 1, 16)) for r in a.reshape(-1, 16)])


def _spmv_data():
    rng = _rng(11)
    lengths = rng.integers(0, 12, 1000)
    row_ptr = _i32(np.concatenate([[0], np.cumsum(lengths)]))
    nnz = int(row_ptr[-1])
    col = _i32(rng.integers(0, 800, nnz))
    val = _i32(rng.integers(-100000, 100000, nnz))
    x = _i32(rng.integers(-100000, 100000, 800))
    return [row_ptr, col, val, x], []


def _spmv_oracle(row_ptr, col, val, x):
    return _i32([int((val[s:e].astype(np.int64) * x[col[s:e]]).sum()) for s, e in zip(row_ptr[:-1], row_ptr[1:])])


def _argmax_data():
    keys = _i32(_rng(12).integers(0, 31, 20000))
    values = _i32(_rng(13).integers(0, 1000, 20000))
    return [keys, values, np.full(32, -1, np.int32)], []


def _argmax_oracle(keys, values, best):
    out = best.copy()
    for i, (k, v) in enumerate(zip(keys, values)):
        out[k] = max(out[k], int(v) * 32768 + 32767 - i)
    return out


def _relax_data():
    rng = _rng(14)
    dist = _i32(rng.integers(0, 10000, 500))
    dist[rng.random(500) < 0.4] = 2**31 - 1
    eu, ev = _i32(rng.integers(0, 500, 20000)), _i32(rng.integers(0, 500, 20000))
    ew = _i32(rng.integers(1, 1000, 20000))
    return [dist, eu, ev, ew, dist.copy()], []


def _relax_oracle(dist, eu, ev, ew, new):
    out = new.copy()
    for u, v, w in zip(eu, ev, ew):
        if dist[u] != 2**31 - 1:
            out[v] = min(out[v], dist[u] + w)
    return out


def _crc_oracle(a):
    import zlib
    return _u32([zlib.crc32(int(v).to_bytes(4, "little")) for v in a])


def _cross(px, py, vx, vy):
    """(inside, on_boundary) with exact integers."""
    inside = False
    for i in range(len(vx)):
        x1, y1 = int(vx[i]), int(vy[i])
        x2, y2 = int(vx[(i + 1) % len(vx)]), int(vy[(i + 1) % len(vx)])
        side = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if side == 0 and min(x1, x2) <= px <= max(x1, x2) and min(y1, y2) <= py <= max(y1, y2):
            return inside, True
        if (y1 > py) != (y2 > py) and (side > 0) == (y2 > y1):
            inside = not inside
    return inside, False


def _polygon_data():
    rng = _rng(15)
    angle = np.sort(rng.random(13)) * 2 * np.pi
    radius = rng.uniform(2000, 9000, 13)
    vx, vy = _i32(np.round(radius * np.cos(angle))), _i32(np.round(radius * np.sin(angle)))
    points = [(int(x), int(y)) for x, y in rng.integers(-9000, 9000, (3000, 2))]
    points = [p for p in points if not _cross(*p, vx, vy)[1]][:2000]
    return [_i32([p[0] for p in points]), _i32([p[1] for p in points]), vx, vy], []


def _date_data():
    days = _i32(_rng(16).integers(0, 100000, 2000))
    days[:6] = [0, 58, 59, 789, 11016, 47540]
    return [days], []


def _date_oracle(days):
    epoch = datetime.date(1970, 1, 1)
    dates = [epoch + datetime.timedelta(int(d)) for d in days]
    return _i32([d.year * 10000 + d.month * 100 + d.day for d in dates])


def _morton_oracle(x, y):
    return _u32([sum(((int(p) >> i & 1) << (2 * i)) | ((int(q) >> i & 1) << (2 * i + 1)) for i in range(16))
                 for p, q in zip(x, y)])


TASKS = {t["id"]: t for t in [
    _task("mulhi", "out[t] = the upper 32 bits of the exact 64-bit product of the unsigned 32-bit values a[t] and b[t].",
          [("a", "u32s"), ("b", "u32s")], _mulhi_data,
          lambda a, b: _u32([(int(x) * int(y)) >> 32 for x, y in zip(a, b)]), 2000, out="u32"),
    _task("modpow", "out[t] = (a[t] raised to the power e[t]) modulo m[t], mathematically exact. All values are unsigned "
          "32-bit, each may be anywhere in the full range, m[t] >= 1. 0^0 counts as 1 (then reduced modulo m).",
          [("a", "u32s"), ("e", "u32s"), ("m", "u32s")], _modpow_data,
          lambda a, e, m: _u32([pow(int(x), int(y), int(z)) for x, y, z in zip(a, e, m)]), 1000, out="u32"),
    _task("box_floor", "out[t] = the average of a[t-2..t+2], using only the positions that exist in a (fewer near the "
          "ends), rounded toward negative infinity. Values are signed; n equals the length of a.",
          [("a", "i32s")], lambda: ([_i32(_rng(8).integers(-1000, 1000, 2000))], []), _box_oracle, 2000),
    _task("median9", "out[t] = the median of the nine values a[(t+k) mod len] for k = 0..8, where len is the length of a. "
          "n equals len.", [("a", "i32s")], lambda: ([_i32(_rng(9).integers(-50, 50, 2000))], []),
          lambda a: _i32([sorted(a[(t + k) % len(a)] for k in range(9))[4] for t in range(len(a))]), 2000),
    _task("edit_distance", "a[t] and b[t] each encode a string of exactly 8 symbols, 2 bits per symbol, symbol i in bits "
          "2*i and 2*i+1. out[t] = the Levenshtein edit distance (insert, delete, substitute, each cost 1) between the two.",
          [("a", "u32s"), ("b", "u32s")], _edit_data,
          lambda a, b: _i32([_edit(int(x), int(y)) for x, y in zip(a, b)]), 2000),
    _task("life_step", "g is a w-by-h grid of 0/1 cells, row-major, that wraps around at all edges. out[t] = the next "
          "state of cell t under Conway's Game of Life. n equals w*h.",
          [("g", "i32s"), ("w", "i32"), ("h", "i32")],
          lambda: ([_i32(_rng(10).integers(0, 2, 48 * 37))], [48, 37]), _life_oracle, 48 * 37),
    _task("run_length", "out[t] = the length of the maximal block of consecutive equal values in a that contains "
          "position t. n equals the length of a.", [("a", "i32s")],
          lambda: ([_i32(np.repeat(_rng(17).integers(0, 4, 600), _rng(18).integers(1, 9, 600))[:2000])], []),
          _run_oracle, 2000),
    _task("lis_row", "a holds rows of 12 values each, row-major. out[t] = the length of the longest strictly increasing "
          "subsequence (not necessarily contiguous) of row t.", [("a", "i32s")],
          lambda: ([_i32(_rng(19).integers(0, 40, 500 * 12))], []), _lis_oracle, 500),
    _task("inversions_row", "a holds rows of 16 values each, row-major. out[t] = the number of pairs i < j in row t "
          "with row[i] > row[j].", [("a", "i32s")],
          lambda: ([_i32(_rng(20).integers(-100, 100, 500 * 16))], []), _inv_oracle, 500),
    _task("spmv", "A sparse matrix is stored in CSR form: the entries of row r are at positions row_ptr[r] up to but not "
          "including row_ptr[r+1] of col and val. out[t] = the dot product of row t with x, in wrapping 32-bit integer "
          "arithmetic.", [("row_ptr", "i32s"), ("col", "i32s"), ("val", "i32s"), ("x", "i32s")],
          _spmv_data, _spmv_oracle, 1000),
    _task("group_argmax", "Thread t handles item t with key keys[t] and value values[t] (0 <= value < 1000, "
          "t < 32768). best starts as all -1. After the run, best[k] must equal the largest of values[i]*32768 + "
          "(32767 - i) over all items i with keys[i] == k, or -1 if there is no such item. There is no out array.",
          [("keys", "i32s"), ("values", "i32s"), ("best", "i32s")], _argmax_data, _argmax_oracle, 20000,
          result="array"),
    _task("relax_edges", "One shortest-path relaxation step. Thread t handles edge t from vertex eu[t] to vertex ev[t] "
          "with weight ew[t] > 0. dist holds current distances; 2147483647 means unreached and such a source must not "
          "update anything. new starts as a copy of dist. After the run new[v] must be the minimum of dist[v] and "
          "dist[u] + w over all edges (u, v, w) with a reached u. There is no out array.",
          [("dist", "i32s"), ("eu", "i32s"), ("ev", "i32s"), ("ew", "i32s"), ("new", "i32s")],
          _relax_data, _relax_oracle, 20000, result="array"),
    _task("crc32", "out[t] = the standard CRC-32 (IEEE 802.3, as computed by zlib) of the 4 bytes of a[t] in "
          "little-endian order.", [("a", "u32s")],
          lambda: ([_rng(21).integers(0, 1 << 32, 2000, dtype=np.uint32)], []), _crc_oracle, 2000, out="u32"),
    _task("in_polygon", "vx, vy are the vertices, in order, of a simple polygon. out[t] = 1 if the point (px[t], py[t]) "
          "is inside it, else 0. All coordinates are integers with absolute value at most 10000 and no point lies on "
          "the boundary. The result must be exact.", [("px", "i32s"), ("py", "i32s"), ("vx", "i32s"), ("vy", "i32s")],
          _polygon_data,
          lambda px, py, vx, vy: _i32([_cross(int(x), int(y), vx, vy)[0] for x, y in zip(px, py)]), 2000),
    _task("civil_date", "days[t] is a number of days since 1970-01-01 (0 <= days[t] < 100000). out[t] = the Gregorian "
          "calendar date of that day, encoded as year*10000 + month*100 + day.", [("days", "i32s")],
          _date_data, _date_oracle, 2000),
    _task("morton", "out[t] = the 32-bit Morton code of the low 16 bits of x[t] and y[t]: bit i of x goes to bit 2*i of "
          "the result, bit i of y to bit 2*i+1.", [("x", "u32s"), ("y", "u32s")],
          lambda: ([_rng(s).integers(0, 1 << 32, 2000, dtype=np.uint32) for s in (22, 23)], []),
          _morton_oracle, 2000, out="u32"),
]}

# SynBit reference solutions: they prove every task is solvable and check the oracles.
SYNBIT_REFERENCE = {
    "mulhi": """def mulhi(t: index, a: u32s, b: u32s) -> u32:
    x = a[t]
    y = b[t]
    xl = x & 65535
    xh = x >> 16
    yl = y & 65535
    yh = y >> 16
    low = xl * yl
    m1 = xh * yl + (low >> 16)
    m2 = xl * yh + (m1 & 65535)
    return xh * yh + (m1 >> 16) + (m2 >> 16)
""",
    "modpow": """def addmod(x: u32, y: u32, m: u32) -> u32:
    if x >= m - y:
        return x - (m - y)
    return x + y

def mulmod(x: u32, y: u32, m: u32) -> u32:
    r = u32(0)
    while y != 0:
        if (y & 1) != 0:
            r = addmod(r, x, m)
        x = addmod(x, x, m)
        y = y >> 1
    return r

def modpow(t: index, a: u32s, e: u32s, m: u32s) -> u32:
    md = m[t]
    b = a[t] % md
    p = e[t]
    r = u32(1) % md
    while p != 0:
        if (p & 1) != 0:
            r = mulmod(r, b, md)
        b = mulmod(b, b, md)
        p = p >> 1
    return r
""",
    "box_floor": """def box_floor(t: index, a: i32s) -> i32:
    s = 0
    c = 0
    for k in range(-2, 3):
        j = t + k
        if j >= 0 and j < len(a):
            s += a[j]
            c += 1
    q = s // c
    if s % c != 0 and s < 0 and q * c > s:
        q = q - 1
    return q
""",
    "median9": """def median9(t: index, a: i32s) -> i32:
    for i in range(9):
        v = a[(t + i) % len(a)]
        less = 0
        same = 0
        for j in range(9):
            w = a[(t + j) % len(a)]
            if w < v:
                less += 1
            if w == v:
                same += 1
        if less <= 4 and less + same > 4:
            return v
    return 0
""",
    "edit_distance": """def edit_distance(t: index, a: u32s, b: u32s) -> i32:
    x = a[t]
    y = b[t]
    pv = u32(255)
    mv = u32(0)
    score = 8
    for j in range(8):
        c = (y >> u32(2 * j)) & 3
        eq = u32(0)
        for i in range(8):
            if ((x >> u32(2 * i)) & 3) == c:
                eq = eq | (u32(1) << u32(i))
        xv = eq | mv
        xh = ((((eq & pv) + pv) ^ pv) | eq) & 255
        ph = (mv | ((xh | pv) ^ 255)) & 255
        mh = pv & xh
        if (ph & 128) != 0:
            score += 1
        if (mh & 128) != 0:
            score -= 1
        ph = ((ph << 1) | 1) & 255
        mh = (mh << 1) & 255
        pv = (mh | ((xv | ph) ^ 255)) & 255
        mv = ph & xv
    return score
""",
    "life_step": """def life_step(t: index, g: i32s, w: i32, h: i32) -> i32:
    x = t % w
    y = t // w
    c = 0
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dx != 0 or dy != 0:
                c += g[((y + dy + h) % h) * w + (x + dx + w) % w]
    if c == 3 or (c == 2 and g[t] == 1):
        return 1
    return 0
""",
    "run_length": """def run_length(t: index, a: i32s) -> i32:
    v = a[t]
    lo = t
    while lo > 0:
        if a[lo - 1] != v:
            break
        lo -= 1
    hi = t
    while hi + 1 < len(a):
        if a[hi + 1] != v:
            break
        hi += 1
    return hi - lo + 1
""",
    "lis_row": """def lis_row(t: index, a: i32s) -> i32:
    best = 0
    for mask in range(1, 4096):
        last = -1
        count = 0
        for i in range(12):
            if (mask & (1 << i)) != 0:
                v = a[t * 12 + i]
                if v <= last:
                    count = -100
                    break
                last = v
                count += 1
        best = max(best, count)
    return best
""",
    "inversions_row": """def inversions_row(t: index, a: i32s) -> i32:
    c = 0
    for i in range(16):
        for j in range(i + 1, 16):
            if a[t * 16 + i] > a[t * 16 + j]:
                c += 1
    return c
""",
    "spmv": """def spmv(t: index, row_ptr: i32s, col: i32s, val: i32s, x: i32s) -> i32:
    s = 0
    for k in range(row_ptr[t], row_ptr[t + 1]):
        s += val[k] * x[col[k]]
    return s
""",
    "group_argmax": """def group_argmax(t: index, keys: i32s, values: i32s, best: i32s) -> None:
    atomic_max(best, keys[t], values[t] * 32768 + 32767 - t)
""",
    "relax_edges": """def relax_edges(t: index, dist: i32s, eu: i32s, ev: i32s, ew: i32s, new: i32s) -> None:
    d = dist[eu[t]]
    if d != 2147483647:
        atomic_min(new, ev[t], d + ew[t])
""",
    "crc32": """def crc32(t: index, a: u32s) -> u32:
    c = u32(4294967295) ^ a[t]
    for i in range(32):
        if (c & 1) != 0:
            c = (c >> 1) ^ u32(3988292384)
        else:
            c = c >> 1
    return c ^ u32(4294967295)
""",
    "in_polygon": """def in_polygon(t: index, px: i32s, py: i32s, vx: i32s, vy: i32s) -> i32:
    x = px[t]
    y = py[t]
    inside = 0
    for i in range(len(vx)):
        j = (i + 1) % len(vx)
        y1 = vy[i]
        y2 = vy[j]
        if (y1 > y) != (y2 > y):
            side = (vx[j] - vx[i]) * (y - y1) - (y2 - y1) * (x - vx[i])
            if (side > 0) == (y2 > y1):
                inside = 1 - inside
    return inside
""",
    "civil_date": """def civil_date(t: index, days: i32s) -> i32:
    z = days[t] + 719468
    era = z // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + 3
    if mp >= 10:
        m = mp - 9
    if m <= 2:
        y += 1
    return y * 10000 + m * 100 + d
""",
    "morton": """def spread(v: u32) -> u32:
    v = v & 65535
    v = (v | (v << 8)) & u32(16711935)
    v = (v | (v << 4)) & u32(252645135)
    v = (v | (v << 2)) & u32(858993459)
    v = (v | (v << 1)) & u32(1431655765)
    return v

def morton(t: index, x: u32s, y: u32s) -> u32:
    return spread(x[t]) | (spread(y[t]) << 1)
""",
}
