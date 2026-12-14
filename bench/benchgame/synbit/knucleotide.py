"""Benchmarks Game k-nucleotide on SynBit: FASTA on stdin, frequencies on stdout.

    python knucleotide.py 0 < in.fasta

Only the ">THREE" section counts. Each thread takes a stretch of 512 letters
and slides a 2-bit window over it (the 9 newest letters in `w0`, the 9 before
them in `w1`, so the last 18 letters are always at hand).

* Pairs go into a table with `atomic_add`, 4096 copies of 16 cells so threads
  rarely meet in the same cell.
* The longer patterns (3, 4, 6, 12 and 18 letters) are compared with the window
  and counted in the thread's own variables; each thread adds them once at the end.
* One-letter counts are not counted at all: they follow from the pair counts plus
  the last letter.

The host only finds the section, checks the 60-column layout and prints.
"""
import sys

import numpy as np

from common import main, run_kernel
from revcomp import LINE, sections

CHUNK = 512
SHARDS = 4096
PATTERN_SHARDS = 256
PATTERNS = ("GGT", "GGTA", "GGTATT", "GGTATTTTAATT", "GGTATTTTAATTTATAGT")
LETTERS = "ACTG"  # 2-bit code of a letter is (byte >> 1) & 3, as in the official programs

KERNEL = '''
def knuc(t: index, length: i32, chunk: i32, data: u32s, pairs: u32s, found: u32s,
         p3: i32, p4: i32, p6: i32, p12: i32, plo: i32, phi: i32) -> None:
    start = t * chunk
    end = start + chunk
    if end > length:
        end = length
    if start < length:
        first = start - 17
        if first < 0:
            first = 0
        line = first // 60
        col = first - line * 60
        q = line * 61 + col
        w0: i32 = 0
        w1: i32 = 0
        n3: u32 = 0
        n4: u32 = 0
        n6: u32 = 0
        n12: u32 = 0
        n18: u32 = 0
        shard = (t & 4095) * 16
        for e in range(first, end):
            byte = i32((data[q >> 2] >> (8 * (q & 3))) & 255)
            c = (byte >> 1) & 3
            w1 = ((w1 << 2) | (w0 >> 16)) & 262143
            w0 = ((w0 << 2) | c) & 262143
            if e >= start:
                if e >= 1:
                    atomic_add(pairs, shard + (w0 & 15), 1)
                if (w0 & 63) == p3:
                    n3 += 1
                if (w0 & 255) == p4:
                    n4 += 1
                if (w0 & 4095) == p6:
                    n6 += 1
                if (((w1 & 63) << 18) | w0) == p12:
                    n12 += 1
                if w0 == plo and w1 == phi:
                    n18 += 1
            q += 1
            col += 1
            if col == 60:
                col = 0
                q += 1
        cell = (t & 255) * 8
        atomic_add(found, cell, n3)
        atomic_add(found, cell + 1, n4)
        atomic_add(found, cell + 2, n6)
        atomic_add(found, cell + 3, n12)
        atomic_add(found, cell + 4, n18)
'''


def code(text):
    value = 0
    for letter in text:
        value = (value << 2) | LETTERS.index(letter)
    return value


def percent(counts):
    """Share of each count in the total, as the official programs compute it (f32, 32-bit wrap)."""
    counts = np.asarray(counts, np.uint32)
    total = np.float32(int(counts.sum(dtype=np.uint64)))
    return (counts * np.uint32(100)).astype(np.float32) / total


def table(counts, width):
    shares = percent(counts)
    order = sorted(range(len(counts)), key=lambda k: (-int(counts[k]), -k))
    lines = []
    for k in order:
        name = "".join(LETTERS[(k >> (2 * i)) & 3] for i in reversed(range(width)))
        lines.append("%s %.3f" % (name, float(shares[k])))
    return "\n".join(lines) + "\n\n"


def solve(_, backend, timer):
    with timer("read"):
        data = sys.stdin.buffer.read()
        for start, body, end, letters in sections(data):
            if data[start:body].startswith(b">THREE"):
                break
        else:
            raise SystemExit("no >THREE section")
        words = np.zeros(-(-(end - body) // 4) + 1, np.uint32)
        words.view(np.uint8)[:end - body] = np.frombuffer(data, np.uint8, end - body, body)
        last = code(chr(data[body + (letters - 1) // LINE * (LINE + 1) + (letters - 1) % LINE]).upper())
    pairs = np.zeros(SHARDS * 16, np.uint32)
    found = np.zeros(PATTERN_SHARDS * 8, np.uint32)
    long_one = PATTERNS[-1]
    scalars = [letters, CHUNK, code(PATTERNS[0]), code(PATTERNS[1]), code(PATTERNS[2]), code(PATTERNS[3]),
               code(long_one[9:]), code(long_one[:9])]
    run_kernel(KERNEL, -(-letters // CHUNK), scalars, [words, pairs, found], backend, timer)
    with timer("output"):
        pair = pairs.reshape(SHARDS, 16).sum(axis=0, dtype=np.uint64)
        single = pair.reshape(4, 4).sum(axis=1)
        single[last] += 1
        hits = found.reshape(PATTERN_SHARDS, 8).sum(axis=0, dtype=np.uint64)
        text = table(single, 1) + table(pair, 2)
        text += "".join("%d\t%s\n" % (hits[i], pattern) for i, pattern in enumerate(PATTERNS))
        sys.stdout.write(text)


if __name__ == "__main__":
    main(solve)
