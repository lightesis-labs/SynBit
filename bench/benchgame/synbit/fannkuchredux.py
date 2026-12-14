"""Benchmarks Game fannkuch-redux on SynBit: checksum and maximum flips.

    python fannkuchredux.py 12 [--backend gpu|cpu]

Integer only, so the output must match the official programs exactly.
Same scheme as the parallel official programs: the N! permutations are cut
into equal blocks by index; a thread turns its first index into a permutation
(factorial number system) and walks the rest with the official "rotate and
count" order, adding +flips for even indexes and -flips for odd ones.
SynBit has no per-thread arrays, so the permutation and the counters live in
registers as 4-bit fields of two u32 words (N <= 12 keeps N! inside i32).
"""
import numpy as np

from common import main, run_kernel

KERNEL = '''
def nib(lo: u32, hi: u32, i: i32) -> u32:
    if i < 8:
        return (lo >> (4 * i)) & 15
    return (hi >> (4 * (i - 8))) & 15


def put_lo(lo: u32, i: i32, v: u32) -> u32:
    if i < 8:
        return (lo & ~(u32(15) << (4 * i))) | (v << (4 * i))
    return lo


def put_hi(hi: u32, i: i32, v: u32) -> u32:
    if i >= 8:
        return (hi & ~(u32(15) << (4 * (i - 8)))) | (v << (4 * (i - 8)))
    return hi


def fannkuch(t: index, n: i32, chunk: i32, total: i32, best_flips: i32s) -> i32:
    start = t * chunk
    plo: u32 = 0x76543210
    phi: u32 = 0xFEDCBA98
    clo: u32 = 0
    chi: u32 = 0
    f = 1
    for i in range(1, n):
        f = f * i
    rest = start
    for i in range(n - 1, 0, -1):
        d = rest // f
        rest = rest % f
        clo = put_lo(clo, i, u32(d))
        chi = put_hi(chi, i, u32(d))
        for r in range(d):
            first = nib(plo, phi, 0)
            for j in range(i):
                v = nib(plo, phi, j + 1)
                plo = put_lo(plo, j, v)
                phi = put_hi(phi, j, v)
            plo = put_lo(plo, i, first)
            phi = put_hi(phi, i, first)
        f = f // i
    checksum = 0
    best = 0
    stop = min(start + chunk, total)
    k = start
    while k < stop:
        m = i32(nib(plo, phi, 0))
        if m != 0:
            flips = 0
            qlo = plo
            qhi = phi
            while m != 0:
                a = 0
                b = m
                while a < b:
                    va = nib(qlo, qhi, a)
                    vb = nib(qlo, qhi, b)
                    qlo = put_lo(qlo, a, vb)
                    qhi = put_hi(qhi, a, vb)
                    qlo = put_lo(qlo, b, va)
                    qhi = put_hi(qhi, b, va)
                    a += 1
                    b -= 1
                flips += 1
                m = i32(nib(qlo, qhi, 0))
            best = max(best, flips)
            checksum += flips if k % 2 == 0 else -flips
        i = 1
        while i < n:
            first = nib(plo, phi, 0)
            for j in range(i):
                v = nib(plo, phi, j + 1)
                plo = put_lo(plo, j, v)
                phi = put_hi(phi, j, v)
            plo = put_lo(plo, i, first)
            phi = put_hi(phi, i, first)
            c = nib(clo, chi, i) + 1
            if c <= u32(i):
                clo = put_lo(clo, i, c)
                chi = put_hi(chi, i, c)
                break
            clo = put_lo(clo, i, u32(0))
            chi = put_hi(chi, i, u32(0))
            i += 1
        k += 1
    best_flips[t] = best
    return checksum
'''

# Enough threads to fill a large card several times over; each walks one block.
THREADS = 1 << 18


def solve(n, backend, timer):
    if not 3 <= n <= 12:
        raise SystemExit("n must be 3..12 (n! has to fit a 32-bit integer)")
    total = int(np.prod(np.arange(1, n + 1)))
    chunk = -(-total // THREADS)
    threads = -(-total // chunk)
    best = np.zeros(threads, np.int32)
    sums = run_kernel(KERNEL, threads, [n, chunk, total], [best.view(np.uint32)], backend, timer)
    with timer("output"):
        print("%d\nPfannkuchen(%d) = %d" % (int(sums.view(np.int32).astype(np.int64).sum()), n, int(best.max())))


if __name__ == "__main__":
    main(solve)
