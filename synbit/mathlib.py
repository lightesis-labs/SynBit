"""Math functions for SynBit kernels, written in SynBit itself.

They are helpers (see inline.py) that expand into ordinary instructions: no new opcodes, no
format change, and every backend runs the same adds, multiplies and divides, so the results are
the same bits on the CPU reference, CUDA and Vulkan. Hardware sqrt/exp/sin differ between
vendors, which is why they are not used.

  abs(x)      i32, u32 or f32 (abs(-0.0) is +0.0; the most negative i32 stays negative)
  floor(x) ceil(x)   f32, exact
  tan(x)      f32 as sin(x)/cos(x); relative error grows near the poles; NaN when |x| > 8192
  sqrt(x)     f32, exact (correctly rounded): not a helper but the SQRT instruction (opcode 45,
              bitmap v4), computed in integer arithmetic on Vulkan; _sqrt() is the old 1-ulp helper
  exp(x)      f32, about 2 ulp for normal results, less exact for subnormal ones
  log(x)      f32, about 2 ulp
  sin(x) cos(x)   f32, absolute error about 1e-7; NaN when |x| > 8192
  pow(x, y)   f32 via exp(y*log(x)); relative error grows with |y*log(x)|
Special values follow IEEE: sqrt(-1), log(-1) are NaN, log(0) is -inf, exp overflows to inf.
Accuracy figures are measured in tests/test_functions.py and docs/FUNCTIONS.md.
"""
import ast

INF = "3.0e38 * 10.0"
NAN = "0.0 / 0.0"


def _power(k):
    return repr(2.0 ** k)


def _sqrt():
    up = "".join(f"        if m >= {_power(2 * k)}:\n            m = m * {_power(-2 * k)}\n            s = s * {_power(k)}\n"
                 for k in (32, 16, 8, 4, 2, 1))
    down = "".join(f"        if m * {_power(2 * k)} < 4.0:\n            m = m * {_power(2 * k)}\n            s = s * {_power(-k)}\n"
                   for k in (32, 32, 16, 8, 4, 2, 1))
    return f"""
def sqrt(x: f32) -> f32:
    if x <= 0.0:
        if x == 0.0:
            return x
        return {NAN}
    if x > 3.4028234e38:
        return x
    m = x
    s = 1.0
    if m >= 1.0:
{up}    else:
{down}    y = (m + 1.0) * 0.5
    y = (y + m / y) * 0.5
    y = (y + m / y) * 0.5
    y = (y + m / y) * 0.5
    y = (y + m / y) * 0.5
    return y * s
"""


def _exp():
    def scale(sign):
        return "".join(f"        if k >= {j}:\n            p = p * {_power(sign * j)}\n            k = k - {j}\n"
                       for j in (64, 64, 32, 16, 8, 4, 2, 1))
    return f"""
def exp(x: f32) -> f32:
    if x != x:
        return x
    if x > 88.72284:
        return {INF}
    if x < -103.97208:
        return 0.0
    n = floor(x * 1.4426950408889634 + 0.5)
    r = x - n * 0.693359375
    r = r - n * -2.12194440e-4
    p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * (0.008333334 + r * (0.0013888889 + r * 0.0001984127))))))
    k = i32(n)
    if k >= 0:
{scale(1)}    else:
        k = 0 - k
{scale(-1)}    return p
"""


def _log():
    up = "".join(f"        if m >= {_power(k)}:\n            m = m * {_power(-k)}\n            e = e + {k}\n"
                 for k in (64, 32, 16, 8, 4, 2, 1))
    down = "".join(f"        if m * {_power(k)} < 2.0:\n            m = m * {_power(k)}\n            e = e - {k}\n"
                   for k in (64, 64, 32, 16, 8, 4, 2, 1))
    return f"""
def log(x: f32) -> f32:
    if x <= 0.0:
        if x == 0.0:
            return 0.0 - {INF}
        return {NAN}
    if x != x:
        return x
    if x > 3.4028234e38:
        return x
    m = x
    e = 0
    if m >= 2.0:
{up}    if m < 1.0:
{down}    if m > 1.4142135:
        m = m * 0.5
        e = e + 1
    f = m - 1.0
    s = f / (2.0 + f)
    z = s * s
    r = 2.0 * s * (1.0 + z * (0.33333334 + z * (0.2 + z * (0.14285715 + z * 0.11111111))))
    fe = f32(e)
    return fe * 0.693359375 + (fe * -2.12194440e-4 + r)
"""


SOURCE = f"""
def abs(x: f32) -> f32:
    r = x
    if x <= 0:
        r = 0 - x
    return r

def floor(x: f32) -> f32:
    if not (x * x < 70368744177664.0):
        return x
    t = f32(i32(x))
    if t == x:
        return x
    if t > x:
        t = t - 1.0
    return t

def ceil(x: f32) -> f32:
    return -floor(-x)
{_exp()}{_log()}
def _sincos(x: f32, phase: i32) -> f32:
    if not (x * x <= 67108864.0):
        return {NAN}
    n = floor(x * 0.6366197723675814 + 0.5)
    r = x - n * 1.5703125
    r = r - n * 4.837512969970703125e-4
    r = r - n * 7.54978995489188216e-8
    q = (i32(n) + phase) & 3
    z = r * r
    if (q & 1) == 0:
        y = r + r * z * (-1.6666654611e-1 + z * (8.3321608736e-3 + z * -1.9515295891e-4))
    else:
        y = 1.0 - 0.5 * z + z * z * (4.166664568298827e-2 + z * (-1.388731625493765e-3 + z * 2.443315711809948e-5))
    if (q & 2) != 0:
        y = -y
    return y

def sin(x: f32) -> f32:
    return _sincos(x, 0)

def cos(x: f32) -> f32:
    return _sincos(x, 1)

def tan(x: f32) -> f32:
    return sin(x) / cos(x)

def pow(x: f32, y: f32) -> f32:
    if y == 0.0:
        return 1.0
    if x == 1.0:
        return 1.0
    if x == 0.0:
        if y > 0.0:
            return 0.0
        return {INF}
    a = x
    negative = 0
    if x < 0.0:
        if floor(y) != y:
            return {NAN}
        a = 0.0 - x
        if floor(y * 0.5) * 2.0 != y:
            negative = 1
    r = exp(y * log(a))
    if negative != 0:
        r = -r
    return r
"""

FUNCTIONS = {f.name: f for f in ast.parse(SOURCE).body}
