"""Benchmarks Game fasta on SynBit: three FASTA sections, 10*N characters.

    python fasta.py 25000000 [--backend gpu|cpu] > out.fasta

The official programs run a random number generator one step after another.
This generator is x -> (3877 x + 29573) mod 139968 from 42, and its constants
give the full period 139968, so the n-th random number of the whole run is
entry n mod 139968 of one table that the host builds once (checked below).
Every character of the output then depends only on its own position, and each
thread writes 4 output bytes (letters and line feeds) without talking to the
others. The letter of a random number comes from the same integer thresholds
as the official Rust program (floor of the f32 running sum times 139968).
"""
import sys

import numpy as np

from common import main, run_kernel

IM, IA, IC, SEED = 139968, 3877, 29573, 42
LINE = 60

KERNEL = '''
def fasta(t: index, length: i32, offset: i32, table: u32s) -> u32:
    size = len(table)
    total = length + (length + 59) // 60
    word: u32 = 0
    for b in range(4):
        p = t * 4 + b
        line = p // 61
        k = line * 60 + (p - line * 61)
        ch: u32 = 0
        if p < total:
            ch = 10
            if p - line * 61 < 60 and k < length:
                ch = table[(k + offset) % size]
        word = word | (ch << (8 * b))
    return word
'''

ALU = (b"GGCCGGGCGCGGTGGCTCACGCCTGTAATCCCAGCACTTTGGGAGGCCGAGGCGGGCGGATCACCTGAGGTCAGGAGTTC"
       b"GAGACCAGCCTGGCCAACATGGTGAAACCCCGTCTCTACTAAAAATACAAAAATTAGCCGGGCGTGGTGGCGCGCGCCTG"
       b"TAATCCCAGCTACTCGGGAGGCTGAGGCAGGAGAATCGCTTGAACCCGGGAGGCGGAGGTTGCAGTGAGCCGAGATCGCG"
       b"CCACTGCACTCCAGCCTGGGCGACAGAGCGAGACTCCGTCTCAAAAA")

IUB = [(b"a", 0.27), (b"c", 0.12), (b"g", 0.12), (b"t", 0.27)] + [(c, 0.02) for c in b"BDHKMNRSVWY"]
HOMO = [(b"a", 0.3029549426680), (b"c", 0.1979883004921), (b"g", 0.1975473066391), (b"t", 0.3015094502008)]


def random_states():
    """The 139968 states after 1, 2, ... steps from the seed; the cycle must close."""
    states = np.empty(IM, np.int64)
    x = SEED
    for i in range(IM):
        x = (x * IA + IC) % IM
        states[i] = x
    if x != SEED:
        raise RuntimeError("the generator does not return to its seed after %d steps" % IM)
    return states


def letters_for(states, mapping):
    """Letter for each state: how many cumulative thresholds are below it (f32 arithmetic as in the Rust program)."""
    letters = np.zeros(16, np.uint32)
    cumulative = np.full(16, 2**31 - 1, np.int64)
    total = np.float32(0)
    for i, (letter, probability) in enumerate(mapping):
        letters[i] = letter[0] if isinstance(letter, bytes) else letter
        total = np.float32(total + np.float32(probability))
        cumulative[i] = int(np.floor(total * np.float32(IM)))
    return letters[(cumulative[:, None] < states[None, :]).sum(axis=0)].astype(np.uint32)


def section(header, length, offset, table, backend, timer, out):
    total = length + -(-length // LINE)
    words = run_kernel(KERNEL, -(-total // 4), [length, offset], [table], backend, timer)
    with timer("output"):
        out.write(header)
        out.write(words.view(np.uint8)[:total].data)


def solve(n, backend, timer):
    with timer("tables"):
        states = random_states()
        iub = letters_for(states, IUB)
        homo = letters_for(states, HOMO)
        alu = np.frombuffer(ALU, np.uint8).astype(np.uint32)
    out = sys.stdout.buffer
    section(b">ONE Homo sapiens alu\n", 2 * n, 0, alu, backend, timer, out)
    section(b">TWO IUB ambiguity codes\n", 3 * n, 0, iub, backend, timer, out)
    # The generator goes on where the second section stopped: 3n numbers used.
    section(b">THREE Homo sapiens frequency\n", 5 * n, (3 * n) % IM, homo, backend, timer, out)


if __name__ == "__main__":
    main(solve)
