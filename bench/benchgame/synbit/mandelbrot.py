"""Benchmarks Game mandelbrot on SynBit: PBM bitmap of the set on stdout.

    python mandelbrot.py 16000 > out.pbm          # card NVIDIA (CUDA)
    python mandelbrot.py 16000 --backend cpu      # SynBit's own CPU backend

Same rules as the official programs (50 rounds, escape when |z| > 2,
c = 2x/N - 1.5 + i(2y/N - 1)), but SynBit has only f32, the official ones
use f64, so a few pixels on the edge of the set differ (bench/benchgame/run.py
counts them). One thread makes 32 pixels = one little-endian u32 of 4 bytes.

As in the official Rust program, the 8 pixels of a byte are iterated together
and only every 4 rounds is it asked whether all of them have escaped (not asked
when the previous byte had a pixel inside the set). Escaped pixels keep being
iterated; they cannot come back, so the bits are those of a pixel at a time.
"""
import sys

import numpy as np

from common import main, run_kernel

PIXELS = range(8)


def kernel():
    """The program text: one line per pixel of a byte, there being no vector type."""

    def step(pad):
        return [line for p in PIXELS for line in (
            f"{pad}zi{p} = (zr{p} + zr{p}) * zi{p} + ci",
            f"{pad}zr{p} = tr{p} - ti{p} + cr{p}",
            f"{pad}tr{p} = zr{p} * zr{p}",
            f"{pad}ti{p} = zi{p} * zi{p}")]

    lines = ["def mandel(t: index, size: i32, words: i32) -> u32:",
             "    y = t // words",
             "    w = t % words",
             "    ci = 2.0 * f32(y) / f32(size) - 1.0",
             "    word: u32 = 0",
             "    byte: u32 = 0",
             "    for k in range(4):",
             "        x = (w * 4 + k) * 8"]
    for p in PIXELS:  # z after the first round is c itself
        lines += [f"        cr{p} = 2.0 * f32(x + {p}) / f32(size) - 1.5",
                  f"        zr{p} = cr{p}",
                  f"        zi{p} = ci",
                  f"        tr{p} = zr{p} * zr{p}",
                  f"        ti{p} = zi{p} * zi{p}"]
    lines.append("        for r in range(12):")
    for _ in range(4):
        lines += step("            ")
    escaped = " and ".join(f"not (tr{p} + ti{p} <= 4.0)" for p in PIXELS)
    lines += [f"            if byte == 0 and {escaped}:",
              "                break"]
    lines += step("        ")
    lines.append("        byte = 0")
    for p in PIXELS:
        lines += [f"        if tr{p} + ti{p} <= 4.0 and x + {p} < size:",
                  f"            byte = byte | {128 >> p}"]
    lines += ["        word = word | (byte << (8 * k))",
              "    return word"]
    return "\n".join(lines) + "\n"


KERNEL = kernel()


def solve(size, backend, timer):
    row_bytes = (size + 7) // 8
    words = (row_bytes + 3) // 4
    out = run_kernel(KERNEL, size * words, [size, words], [], backend, timer)
    rows = out.view(np.uint8).reshape(size, words * 4)[:, :row_bytes]
    with timer("output"):
        sys.stdout.buffer.write(b"P4\n%d %d\n" % (size, size))
        sys.stdout.buffer.write(rows.tobytes())


if __name__ == "__main__":
    main(solve)
