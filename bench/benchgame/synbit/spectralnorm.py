"""Benchmarks Game spectral-norm on SynBit: prints the norm with 9 decimals.

    python spectralnorm.py 5500 [--backend gpu|cpu]

Same algorithm as the official programs: 10 rounds of v = AᵀA·u, u = AᵀA·v
with A[i][j] = 1 / ((i+j)(i+j+1)/2 + i + 1), then sqrt(u·v / v·v). Each
matrix-vector product is one launch. On the CPU a thread sums two rows side by
side, as the official Rust program does, so neither sum waits for the other; on
a card a thread sums one row, to keep as many threads as there are rows.
SynBit has only f32 (the official programs use f64), so the printed digits
differ after about the 6th decimal; the two final dot products are done in f64
on the host.
"""
import numpy as np

from common import as_u32, main, run_kernel
from synbit.ispc_cpu import MIN_THREADS

ROWS_ON_CPU = 2  # 4 was no faster


def kernel(divisor_index, rows):
    """Thread t sums rows t, t + m, ... into o0[t], o1[t], ... (m threads).

    `divisor_index` is the index added in the denominator: the row for A·x, the
    column for Aᵀ·x. Kahan (compensated) sums: a plain f32 sum of 5500 terms
    gave 1.274222710 (5 right decimals), this one 1.274224138 (7), at the same
    speed on the card.
    """
    outputs = ", ".join(f"o{k}: f32s" for k in range(rows))
    lines = [f"def product(t: index, m: i32, x: f32s, {outputs}) -> i32:"]
    for k in range(rows):
        lines += [f"    row{k} = t + m * {k}", f"    s{k} = 0.0", f"    c{k} = 0.0"]
    lines += ["    for j in range(len(x)):",
              "        v = x[j]"]
    for k in range(rows):
        lines += [f"        ij{k} = row{k} + j",
                  f"        y{k} = v / f32(ij{k} * (ij{k} + 1) // 2 + {divisor_index.format(k=k)} + 1) - c{k}",
                  f"        z{k} = s{k} + y{k}",
                  f"        c{k} = (z{k} - s{k}) - y{k}",
                  f"        s{k} = z{k}"]
    for k in range(rows):
        lines += [f"    if row{k} < len(x):",
                  f"        o{k}[t] = s{k}"]
    lines.append("    return 0")
    return "\n".join(lines) + "\n"


def product(x, divisor_index, rows, backend, timer):
    threads = -(-len(x) // rows)
    outputs = [np.zeros(threads, np.uint32) for _ in range(rows)]
    run_kernel(kernel(divisor_index, rows), threads, [threads], [as_u32(x), *outputs], backend, timer)
    return np.concatenate(outputs)[:len(x)].view(np.float32)


def times_ata(x, backend, timer):
    # Fewer than MIN_THREADS threads are interpreted on the CPU, not compiled.
    rows = ROWS_ON_CPU if backend == "cpu" and len(x) >= ROWS_ON_CPU * MIN_THREADS else 1
    y = product(x, "row{k}", rows, backend, timer)  # A·x
    return product(y, "j", rows, backend, timer)  # Aᵀ·y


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
