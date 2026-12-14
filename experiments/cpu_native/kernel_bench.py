"""Time only the computation: translated kernels against hand-written AVX2 (hand.c).

    python3 kernel_bench.py [--repeats 9] [--threads 1 16] [--out FILE]

Same arithmetic, so the outputs must be the same bits (checked). No Python start, no
compilation and no file output in the times. Median and best of the repeats.
fannkuch has no hand-written twin here: the Rust program computes the same integers.
"""
import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench", "benchgame", "synbit"))

import native  # noqa: E402
import synbit  # noqa: E402
import fannkuchredux  # noqa: E402
import mandelbrot  # noqa: E402
import spectralnorm  # noqa: E402


def hand_written():
    with tempfile.TemporaryDirectory() as work:
        library = os.path.join(work, "hand.so")
        subprocess.run(["gcc", *native.CFLAGS, os.path.join(HERE, "hand.c"), "-o", library], check=True)
        found = ctypes.CDLL(library)
    entries = {name: getattr(found, name) for name in ("mandel", "times_a", "times_at")}
    for entry in entries.values():
        entry.restype = ctypes.c_int
        entry.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.c_void_p, ctypes.c_int]
    return entries


# The same arithmetic with one thread per pixel: neighbouring lanes then hold neighbouring pixels,
# which leave the loop at about the same time. Its output is one number per pixel, not packed bits.
MANDEL_PIXEL = '''
def mandel_pixel(t: index, size: i32) -> u32:
    ci = 2.0 * f32(t // size) / f32(size) - 1.0
    cr = 2.0 * f32(t % size) / f32(size) - 1.5
    zr = 0.0
    zi = 0.0
    tr = 0.0
    ti = 0.0
    i = 0
    while i < 50 and tr + ti <= 4.0:
        zi = 2.0 * zr * zi + ci
        zr = tr - ti + cr
        tr = zr * zr
        ti = zi * zi
        i += 1
    if tr + ti <= 4.0:
        return 1
    return 0
'''


def cases():
    size = 4000
    words = (size + 31) // 32
    yield "mandel", mandelbrot.KERNEL, size * words, [size, words], []
    yield "mandel_pixel", MANDEL_PIXEL, size * size, [size], []
    x = (1 + np.arange(5500, dtype=np.float32) % 7).view(np.uint32)
    yield "times_a", spectralnorm.TIMES_A, x.size, [], [x]
    yield "times_at", spectralnorm.TIMES_AT, x.size, [], [x]
    n, total = 10, 3628800
    chunk = 100
    yield "fannkuch", fannkuchredux.KERNEL, total // chunk, [n, chunk, total], [np.zeros(total // chunk, np.uint32)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--threads", type=int, nargs="*", default=[1, len(os.sched_getaffinity(0))])
    parser.add_argument("--modes", nargs="*", default=["scalar", "ispc8", "ispc16"], choices=native.MODES)
    parser.add_argument("--out")
    args = parser.parse_args()
    hand, report = hand_written(), []
    for name, source, n, scalars, arrays in cases():
        p = synbit.compile_source(source)
        words = np.array(scalars, np.uint32)
        lengths = np.array([len(a) for a in arrays], np.uint32)
        pointers = (ctypes.c_void_p * max(1, len(arrays)))(*[a.ctypes.data for a in arrays])
        entries = {mode: native.build(p, mode) for mode in args.modes}
        if name in hand:
            entries["hand"] = hand[name]
        for threads in args.threads:
            times, expected = {}, None
            outs = {mode: np.zeros(n, np.uint32) for mode in entries}
            times = {mode: [] for mode in entries}
            for _ in range(args.repeats):  # interleaved: other work on the machine hits all alike
                for mode, entry in entries.items():
                    out = outs[mode]
                    begin = time.perf_counter()
                    fault = entry(n, words.ctypes.data, pointers, lengths.ctypes.data, out.ctypes.data, threads)
                    times[mode].append((time.perf_counter() - begin) * 1000)
                    if fault:
                        raise SystemExit(f"{name} {mode} faulted")
                    expected = out.copy() if expected is None else expected
                    if not np.array_equal(out, expected):
                        raise SystemExit(f"{name} {mode}: wrong result")
            row = {"kernel": name, "threads": threads,
                   "ms": {mode: {"median": round(statistics.median(t), 2), "best": round(min(t), 2)}
                          for mode, t in times.items()}}
            report.append(row)
            print(json.dumps(row), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
