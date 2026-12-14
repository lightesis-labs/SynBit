"""Benchmarks Game reverse-complement on SynBit: FASTA on stdin, FASTA on stdout.

    python revcomp.py 0 < in.fasta > out.fasta

Each section is read backwards and every letter replaced by its complement,
in lines of 60. The output byte at position p of a section comes from one input
byte whose position follows from p alone, so one thread writes 4 output bytes
(gathering from the file as the card holds it) without talking to the others.
The host only finds the headers and checks that every line is 60 letters wide,
which is what the formula needs; any other layout stops with an error.
"""
import sys

import numpy as np

from common import main, run_kernel

LINE = 60

KERNEL = '''
def revcomp(t: index, m: i32, base: i32, data: u32s, comp: u32s) -> u32:
    total = m + (m + 59) // 60
    word: u32 = 0
    for b in range(4):
        p = t * 4 + b
        line = p // 61
        col = p - line * 61
        k = line * 60 + col
        ch: u32 = 0
        if p < total:
            ch = 10
            if col < 60 and k < m:
                s = m - 1 - k
                q = base + (s // 60) * 61 + s % 60
                ch = comp[i32((data[q >> 2] >> (8 * (q & 3))) & 255)]
        word = word | (ch << (8 * b))
    return word
'''


def complement_table():
    """Same mapping as the official programs: IUPAC letters of either case to the upper-case complement."""
    table = np.arange(256, dtype=np.uint32)
    for letter, complement in zip(b"ABCDGHKMNRSTUVWY", b"TVGHCDMKNYSAABWR"):
        table[letter] = complement
        table[letter + 32] = complement
    return table


def sections(data):
    """(header start, body start, body end, letters) of each section; layout checked."""
    bytes_ = np.frombuffer(data, np.uint8)
    starts = np.flatnonzero(bytes_ == ord(">"))
    ends = np.append(starts[1:], len(bytes_))
    found = []
    for start, end in zip(starts, ends):
        body = start + data.index(b"\n", start) - start + 1
        length = end - body
        full, rest = divmod(length, LINE + 1)
        letters = full * LINE + max(rest - 1, 0)
        lines = full + (1 if rest else 0)
        if length and (bytes_[end - 1] != 10 or np.count_nonzero(bytes_[body:end] == 10) != lines
                       or not (bytes_[body + LINE:end:LINE + 1] == 10).all()):
            raise SystemExit("every line of a section must be %d letters wide" % LINE)
        found.append((start, body, end, letters))
    return found


def solve(_, backend, timer):
    with timer("read"):
        data = sys.stdin.buffer.read()
        words = np.zeros(-(-len(data) // 4), np.uint32)
        words.view(np.uint8)[:len(data)] = np.frombuffer(data, np.uint8)
        table = complement_table()
        layout = sections(data)
    out = sys.stdout.buffer
    for start, body, end, letters in layout:
        total = letters + -(-letters // LINE)
        result = run_kernel(KERNEL, -(-total // 4), [letters, body], [words, table], backend, timer)
        with timer("output"):
            out.write(data[start:body])
            out.write(result.view(np.uint8)[:total].data)


if __name__ == "__main__":
    main(solve)
