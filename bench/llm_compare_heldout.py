"""16 held-out one-kernel tasks, written before the language fixes they are used to judge.

Same record format as llm_compare_tasks.py. Run them before and after a change to the language
so an improvement is not only a fit to the tasks whose errors motivated the change.
"""
import datetime

import numpy as np

from llm_compare_tasks import M32, _i32, _rng, _task, _u32


def _bits(salt, size=2000, high=1 << 32):
    return _rng(salt).integers(0, high, size, dtype=np.uint32)


def _bitrev8(a):
    return _u32([sum(int(f"{(int(v) >> s) & 255:08b}"[::-1], 2) << s for s in (0, 8, 16, 24)) for v in a])


def _gray(a):
    out = []
    for v in a:
        value, rest = int(v), int(v) >> 1
        while rest:
            value ^= rest
            rest >>= 1
        out.append(value)
    return _u32(out)


def _lcm_data():
    return [_rng(s).integers(1, 100000, 2000, dtype=np.uint32) for s in (103, 104)], []


def _icbrt(v):
    low, high = 0, 1626
    while low + 1 < high:
        mid = (low + high) // 2
        low, high = (mid, high) if mid ** 3 <= v else (low, mid)
    return low


def _icbrt_data():
    a = _bits(105)
    a[:6] = [0, 1, 7, 8, M32, 1625 ** 3 - 1]
    return [a], []


def _clz_ctz_data():
    a = _bits(106) >> (_bits(107, high=32)) << (_bits(108, high=32))
    a[:4] = [0, 1, M32, 1 << 31]
    return [a], []


def _clz_ctz(a):
    return _i32([(32 - int(v).bit_length()) * 100 + ((int(v) & -int(v)).bit_length() - 1) if v else 3232 for v in a])


def _xorshift(a, k):
    out = []
    for x, steps in zip(a, k):
        x = int(x)
        for _ in range(int(steps)):
            x ^= (x << 13) & M32
            x ^= x >> 17
            x ^= (x << 5) & M32
        out.append(x)
    return _u32(out)


def _digits_data():
    a = _i32(_rng(110).integers(-2**31 + 1, 2**31, 2000))
    a[:4] = [0, -1, 2**31 - 1, -2**31 + 1]
    return [a], [7]


def _digits(a, b):
    out = []
    for v in a:
        rest, total = abs(int(v)), 0
        while rest:
            total += rest % b
            rest //= b
        out.append(total if v >= 0 else -total)
    return _i32(out)


def _satmul_data():
    rng = _rng(111)
    a, b = (_i32(rng.integers(-2**31, 2**31, 2000) >> rng.integers(0, 31, 2000)) for _ in range(2))
    a[:4], b[:4] = [-2**31, -2**31, 65536, -65536], [-1, 1, 32768, 32768]
    return [a, b], []


def _rows(salt, rows, width, low, high):
    return _i32(_rng(salt).integers(low, high, rows * width))


def _distinct_data():
    a = _rows(112, 500, 16, 0, 1000).reshape(500, 16)
    a %= _rng(113).integers(1, 20, (500, 1)).astype(np.int32)  # rows with few and many repeats
    return [a.ravel()], []


def _second(a):
    out = []
    for row in a.reshape(-1, 10):
        values = sorted({int(v) for v in row}, reverse=True)
        out.append(values[1] if len(values) > 1 else -2**31)
    return _i32(out)


def _second_data():
    a = _rows(114, 500, 10, -20, 20)
    a[:10] = 5
    return [a], []


def _nibble_data():
    a, noise = _bits(115), _bits(116) & _bits(117) & _bits(118)
    return [a, a ^ noise], []


def _weekday_data():
    start = datetime.date(1900, 1, 1)
    dates = [start + datetime.timedelta(int(d)) for d in _rng(119).integers(0, 73000, 2000)]
    return [_i32([d.year for d in dates]), _i32([d.month for d in dates]), _i32([d.day for d in dates])], []


def _kadane(a):
    out = []
    for row in a.reshape(-1, 32):
        best = run = int(row[0])
        for v in row[1:]:
            run = max(int(v), run + int(v))
            best = max(best, run)
        out.append(best)
    return _i32(out)


def _totals_data():
    keys = _i32(_rng(121).integers(0, 16, 20000))
    values = _i32(_rng(122).integers(-1000, 1000, 20000))
    return [keys, values, np.zeros(32, np.int32)], []


def _totals(keys, values, totals):
    out = totals.copy()
    np.add.at(out, keys, values)
    np.add.at(out, keys + 16, 1)
    return out


def _nearest_data():
    rng = _rng(123)
    px, py = (_i32(rng.integers(-100, 101, 2000)) for _ in range(2))
    cx, cy = (_i32(rng.integers(-100, 101, 48)) for _ in range(2))
    return [px, py, cx, cy], []


def _nearest(px, py, cx, cy):
    distance = (px[:, None].astype(np.int64) - cx) ** 2 + (py[:, None].astype(np.int64) - cy) ** 2
    return _i32(distance.argmin(axis=1))


def _rotl_data():
    return [_bits(124), _bits(125), _i32(_rng(126).integers(0, 1000, 2000))], []


def _rotl(a, b, r):
    return _i32([bin((((int(x) << (int(s) % 32)) | (int(x) >> ((32 - int(s) % 32) % 32))) & M32) & int(y)).count("1")
                 for x, y, s in zip(a, b, r)])


TASKS = {t["id"]: t for t in [
    _task("bitrev8", "out[t] = a[t] with the order of the 8 bits reversed inside each of its four bytes.",
          [("a", "u32s")], lambda: ([_bits(101)], []), _bitrev8, 2000, out="u32"),
    _task("gray_decode", "out[t] = the integer whose binary reflected Gray code is a[t].",
          [("a", "u32s")], lambda: ([_bits(102)], []), _gray, 2000, out="u32"),
    _task("lcm_wrap", "out[t] = the least common multiple of a[t] and b[t] (1 <= both < 100000), reduced modulo 2^32.",
          [("a", "u32s"), ("b", "u32s")], _lcm_data,
          lambda a, b: _u32([int(np.lcm(int(x), int(y))) & M32 for x, y in zip(a, b)]), 2000, out="u32"),
    _task("icbrt", "out[t] = the largest integer r with r*r*r <= a[t], exact for every unsigned 32-bit value.",
          [("a", "u32s")], _icbrt_data, lambda a: _u32([_icbrt(int(v)) for v in a]), 2000, out="u32"),
    _task("clz_ctz", "out[t] = (number of leading zero bits of a[t]) * 100 + (number of trailing zero bits of a[t]), "
          "for 32-bit a[t]. For a[t] = 0 both counts are 32.", [("a", "u32s")], _clz_ctz_data, _clz_ctz, 2000),
    _task("xorshift", "Starting from the unsigned 32-bit x = a[t], apply k[t] times (0 <= k[t] < 64): x ^= x << 13; "
          "x ^= x >> 17; x ^= x << 5, all in 32 bits. out[t] = the final x.", [("a", "u32s"), ("k", "i32s")],
          lambda: ([_bits(109), _i32(_rng(127).integers(0, 64, 2000))], []), _xorshift, 2000, out="u32"),
    _task("digit_sum_base", "out[t] = the sum of the digits of |a[t]| written in base b (2 <= b <= 36), negated when "
          "a[t] < 0. a[t] is never -2147483648.", [("a", "i32s"), ("b", "i32")], _digits_data, _digits, 2000),
    _task("sat_mul", "out[t] = the exact product a[t] * b[t] of signed 32-bit values, clamped to the signed 32-bit range.",
          [("a", "i32s"), ("b", "i32s")], _satmul_data,
          lambda a, b: _i32([max(-2**31, min(2**31 - 1, int(x) * int(y))) for x, y in zip(a, b)]), 2000),
    _task("distinct_count", "a holds rows of 16 values each, row-major. out[t] = the number of distinct values in row t.",
          [("a", "i32s")], _distinct_data,
          lambda a: _i32([len(set(row.tolist())) for row in a.reshape(-1, 16)]), 500),
    _task("second_distinct", "a holds rows of 10 values each, row-major. out[t] = the second largest distinct value in "
          "row t, or -2147483648 if the row has only one distinct value.", [("a", "i32s")], _second_data, _second, 500),
    _task("nibble_matches", "out[t] = how many of the 8 aligned 4-bit groups of a[t] and b[t] are equal.",
          [("a", "u32s"), ("b", "u32s")], _nibble_data,
          lambda a, b: _i32([sum((int(x) >> s) & 15 == (int(y) >> s) & 15 for s in range(0, 32, 4))
                             for x, y in zip(a, b)]), 2000),
    _task("weekday", "y[t], m[t], d[t] form a valid Gregorian date between 1900 and 2100. out[t] = its day of the week, "
          "0 = Monday through 6 = Sunday.", [("y", "i32s"), ("m", "i32s"), ("d", "i32s")], _weekday_data,
          lambda y, m, d: _i32([datetime.date(int(a), int(b), int(c)).weekday() for a, b, c in zip(y, m, d)]), 2000),
    _task("max_subarray", "a holds rows of 32 values each, row-major. out[t] = the largest sum of a non-empty contiguous "
          "run of row t.", [("a", "i32s")], lambda: ([_rows(120, 500, 32, -100, 100)], []), _kadane, 500),
    _task("group_totals", "Thread t handles item t with key keys[t] (0 <= key < 16) and value values[t]. totals has 32 "
          "elements and starts as zeros. After the run totals[k] must be the sum of the values with key k and "
          "totals[16 + k] the number of items with key k. There is no out array.",
          [("keys", "i32s"), ("values", "i32s"), ("totals", "i32s")], _totals_data, _totals, 20000, result="array"),
    _task("nearest", "(cx[j], cy[j]) are centres. out[t] = the index j of the centre closest to the point "
          "(px[t], py[t]) by Euclidean distance, the smallest index on ties. All coordinates have absolute value at "
          "most 100.", [("px", "i32s"), ("py", "i32s"), ("cx", "i32s"), ("cy", "i32s")], _nearest_data, _nearest, 2000),
    _task("rotl_and_count", "Rotate the 32-bit a[t] left by (r[t] mod 32) bits, AND the result with b[t]; out[t] = the "
          "number of 1 bits. r[t] >= 0.", [("a", "u32s"), ("b", "u32s"), ("r", "i32s")], _rotl_data, _rotl, 2000),
]}

SYNBIT_REFERENCE = {
    "bitrev8": """def bitrev8(t: index, a: u32s) -> u32:
    x = a[t]
    x = ((x >> 1) & u32(1431655765)) | ((x & u32(1431655765)) << 1)
    x = ((x >> 2) & u32(858993459)) | ((x & u32(858993459)) << 2)
    x = ((x >> 4) & u32(252645135)) | ((x & u32(252645135)) << 4)
    return x
""",
    "gray_decode": """def gray_decode(t: index, a: u32s) -> u32:
    x = a[t]
    x = x ^ (x >> 16)
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    return x ^ (x >> 1)
""",
    "lcm_wrap": """def lcm_wrap(t: index, a: u32s, b: u32s) -> u32:
    x = a[t]
    y = b[t]
    while y != 0:
        r = x % y
        x = y
        y = r
    return (a[t] // x) * b[t]
""",
    "icbrt": """def icbrt(t: index, a: u32s) -> u32:
    x = a[t]
    lo = u32(0)
    hi = u32(1625)
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if mid * mid * mid <= x:
            lo = mid
        else:
            hi = mid - 1
    return lo
""",
    "clz_ctz": """def clz_ctz(t: index, a: u32s) -> i32:
    x = a[t]
    if x == 0:
        return 3232
    lead = 0
    y = x
    while (y & u32(2147483648)) == 0:
        y = y << 1
        lead += 1
    trail = 0
    while (x & 1) == 0:
        x = x >> 1
        trail += 1
    return lead * 100 + trail
""",
    "xorshift": """def xorshift(t: index, a: u32s, k: i32s) -> u32:
    x = a[t]
    for i in range(k[t]):
        x = x ^ (x << 13)
        x = x ^ (x >> 17)
        x = x ^ (x << 5)
    return x
""",
    "digit_sum_base": """def digit_sum_base(t: index, a: i32s, b: i32) -> i32:
    x = a[t]
    if x < 0:
        x = 0 - x
    s = 0
    while x > 0:
        s += x % b
        x = x // b
    if a[t] < 0:
        return 0 - s
    return s
""",
    "sat_mul": """def sat_mul(t: index, a: i32s, b: i32s) -> i32:
    x = a[t]
    y = b[t]
    if x == 0 or y == 0:
        return 0
    ux = u32(x)
    if x < 0:
        ux = u32(0) - ux
    uy = u32(y)
    if y < 0:
        uy = u32(0) - uy
    negative = (x < 0) != (y < 0)
    limit = u32(2147483647)
    if negative:
        limit = u32(2147483648)
    if ux > limit // uy:
        if negative:
            return -2147483648
        return 2147483647
    return x * y
""",
    "distinct_count": """def distinct_count(t: index, a: i32s) -> i32:
    count = 0
    for i in range(16):
        seen = 0
        for j in range(i):
            if a[t * 16 + j] == a[t * 16 + i]:
                seen = 1
        if seen == 0:
            count += 1
    return count
""",
    "second_distinct": """def second_distinct(t: index, a: i32s) -> i32:
    top = -2147483648
    for i in range(10):
        top = max(top, a[t * 10 + i])
    second = -2147483648
    for i in range(10):
        v = a[t * 10 + i]
        if v < top:
            second = max(second, v)
    return second
""",
    "nibble_matches": """def nibble_matches(t: index, a: u32s, b: u32s) -> i32:
    x = a[t] ^ b[t]
    c = 0
    for i in range(8):
        if (x & 15) == 0:
            c += 1
        x = x >> 4
    return c
""",
    "weekday": """def weekday(t: index, y: i32s, m: i32s, d: i32s) -> i32:
    year = y[t]
    month = m[t]
    if month < 3:
        month += 12
        year -= 1
    days = d[t] + (13 * (month + 1)) // 5 + year + year // 4 - year // 100 + year // 400
    return (days + 5) % 7
""",
    "max_subarray": """def max_subarray(t: index, a: i32s) -> i32:
    best = a[t * 32]
    run = best
    for i in range(1, 32):
        v = a[t * 32 + i]
        run = max(v, run + v)
        best = max(best, run)
    return best
""",
    "group_totals": """def group_totals(t: index, keys: i32s, values: i32s, totals: i32s) -> None:
    atomic_add(totals, keys[t], values[t])
    atomic_add(totals, 16 + keys[t], 1)
""",
    "nearest": """def nearest(t: index, px: i32s, py: i32s, cx: i32s, cy: i32s) -> i32:
    best = 0
    distance = 2147483647
    for j in range(len(cx)):
        dx = px[t] - cx[j]
        dy = py[t] - cy[j]
        d = dx * dx + dy * dy
        if d < distance:
            distance = d
            best = j
    return best
""",
    "rotl_and_count": """def rotl_and_count(t: index, a: u32s, b: u32s, r: i32s) -> i32:
    s = u32(r[t] % 32)
    x = a[t]
    if s != 0:
        x = (x << s) | (x >> (u32(32) - s))
    x = x & b[t]
    c = 0
    while x != 0:
        x = x & (x - 1)
        c += 1
    return c
""",
}
