"""Benchmarks Game fannkuch-redux on SynBit: checksum and maximum flips.

    python fannkuchredux.py 12 [--backend gpu|cpu]

Integer only, so the output must match the official programs exactly.
Same scheme as the parallel official programs: the N! permutations are cut
into equal blocks by index; a thread turns its first index into a permutation
(factorial number system) and walks the rest with the official "rotate and
count" order, adding +flips for even indexes and -flips for odd ones.
SynBit has no per-thread arrays, so the permutation and the counters live in
registers as 4-bit fields of two u32 words (N <= 12 keeps N! inside i32).
The official Rust program flips and rotates the whole permutation with one
byte-shuffle instruction; here the same is done with shifts and masks on the
two words, a fixed number of operations whatever the length.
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


def reverse_nibbles(w: u32) -> u32:
    a = ((w >> 4) & 0x0F0F0F0F) | ((w & 0x0F0F0F0F) << 4)
    b = ((a >> 8) & 0x00FF00FF) | ((a & 0x00FF00FF) << 8)
    return (b >> 16) | (b << 16)


# Rotate the first i + 1 fields left by one, one word of the result each.
def rotate_lo(lo: u32, hi: u32, i: i32) -> u32:
    if i < 8:
        mask = u32(0xFFFFFFFF) >> u32(28 - 4 * i)
        return (lo & ~mask) | ((lo & mask) >> 4) | ((lo & 15) << u32(4 * i))
    return (lo >> 4) | (hi << 28)


def rotate_hi(lo: u32, hi: u32, i: i32) -> u32:
    if i < 8:
        return hi
    mask = u32(0xFFFFFFFF) >> u32(60 - 4 * i)
    return (hi & ~mask) | ((hi & mask) >> 4) | ((lo & 15) << u32(4 * (i - 8)))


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
            high = rotate_hi(plo, phi, i)
            plo = rotate_lo(plo, phi, i)
            phi = high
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
                # Reverse fields 0..m: reverse whole words, then shift the part into place.
                if m < 8:
                    shift = u32(28 - 4 * m)
                    qlo = (qlo & ~(u32(0xFFFFFFFF) >> shift)) | (reverse_nibbles(qlo) >> shift)
                else:
                    shift = u32(60 - 4 * m)
                    top = reverse_nibbles(qlo)
                    qlo = (reverse_nibbles(qhi) >> shift) | (top << (32 - shift))
                    qhi = (qhi & ~(u32(0xFFFFFFFF) >> shift)) | (top >> shift)
                flips += 1
                m = i32(qlo & 15)
            best = max(best, flips)
            checksum += flips if k % 2 == 0 else -flips
        i = 1
        while i < n:
            high = rotate_hi(plo, phi, i)
            plo = rotate_lo(plo, phi, i)
            phi = high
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
