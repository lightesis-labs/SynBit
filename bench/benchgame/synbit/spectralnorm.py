"""Benchmarks Game spectral-norm on SynBit: prints the norm with 9 decimals.

    python spectralnorm.py 5500 [--backend gpu|cpu]

Same algorithm as the official programs: 10 rounds of v = AᵀA·u, u = AᵀA·v
with A[i][j] = 1 / ((i+j)(i+j+1)/2 + i + 1), then sqrt(u·v / v·v). Each
matrix-vector product is one launch of N threads, one row each. SynBit has
only f32 (the official programs use f64), so the printed digits differ after
about the 6th decimal; the two final dot products are done in f64 on the host.
"""
import numpy as np

from common import as_u32, main, run_kernel

# times_a: out[i] = sum_j A[i][j] x[j];  times_at: out[i] = sum_j A[j][i] x[j].
# Kahan (compensated) sums: a plain f32 sum of 5500 terms gave 1.274222710
# (5 right decimals), this one 1.274224138 (7), at the same speed on the card.
TIMES_A = '''
def times_a(t: index, x: f32s) -> f32:
    s = 0.0
    c = 0.0
    for j in range(len(x)):
        ij = t + j
        y = x[j] / f32(ij * (ij + 1) // 2 + t + 1) - c
        z = s + y
        c = (z - s) - y
        s = z
    return s
'''

TIMES_AT = '''
def times_at(t: index, x: f32s) -> f32:
    s = 0.0
    c = 0.0
    for j in range(len(x)):
        ij = t + j
        y = x[j] / f32(ij * (ij + 1) // 2 + j + 1) - c
        z = s + y
        c = (z - s) - y
        s = z
    return s
'''


def times_ata(x, backend, timer):
    n = len(x)
    y = run_kernel(TIMES_A, n, [], [as_u32(x)], backend, timer).view(np.float32)
    return run_kernel(TIMES_AT, n, [], [as_u32(y)], backend, timer).view(np.float32)


def solve(n, backend, timer):
    u = np.ones(n, np.float32)
    for _ in range(10):
        v = times_ata(u, backend, timer)
        u = times_ata(v, backend, timer)
    with timer("output"):
        u64, v64 = u.astype(np.float64), v.astype(np.float64)
        print("%0.9f" % np.sqrt(np.dot(u64, v64) / np.dot(v64, v64)))


if __name__ == "__main__":
    main(solve)
