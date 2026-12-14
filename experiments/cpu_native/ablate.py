"""Where the gap between the ISPC mandelbrot and the hand-written one comes from (one thread).

    python3 ablate.py [--repeats 7] [--out FILE]

Takes one thing away from the ISPC version (the jump budget) and adds one thing to the
hand-written version (keeping every value of a lane that has left the loop, by masked
blends, as ISPC must do). Measurement only: the version without budget is never offered.
"""
import argparse
import ctypes
import json
import os
import statistics
import subprocess
import tempfile
import time
from unittest import mock

import numpy as np

import kernel_bench
from synbit import ispc_translate as ispc
import native
import synbit

BUDGET = {"if ((varying u32)budget == 0) { *fault = 1; break; }": "", "--budget;": ""}
KEPT = {
    "zi = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(two, zr), zi), ci);":
        "zi = _mm256_blendv_ps(zi, _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(two, zr), zi), ci), in);",
    "zr = _mm256_add_ps(_mm256_sub_ps(tr, ti), cr);":
        "zr = _mm256_blendv_ps(zr, _mm256_add_ps(_mm256_sub_ps(tr, ti), cr), in);",
    "tr = _mm256_mul_ps(zr, zr);": "tr = _mm256_blendv_ps(tr, _mm256_mul_ps(zr, zr), in);",
    "ti = _mm256_mul_ps(zi, zi);": "ti = _mm256_blendv_ps(ti, _mm256_mul_ps(zi, zi), in);",
}


def swap(text, changes):
    for old, new in changes.items():
        if old not in text:
            raise SystemExit(f"nothing to change: {old}")
        text = text.replace(old, new)
    return text


def compiled(text):
    with tempfile.TemporaryDirectory() as work:
        source, library = os.path.join(work, "h.c"), os.path.join(work, "h.so")
        with open(source, "w") as f:
            f.write(text)
        subprocess.run(["gcc", *native.CFLAGS, source, "-o", library], check=True)
        entry = ctypes.CDLL(library).mandel
    entry.restype = ctypes.c_int
    entry.argtypes = [ctypes.c_uint32, *[ctypes.c_void_p] * 4, ctypes.c_int]
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--out")
    args = parser.parse_args()
    _, source, n, scalars, _ = next(kernel_bench.cases())
    p = synbit.compile_source(source)
    with open(os.path.join(kernel_bench.HERE, "hand.c"), encoding="utf-8") as f:
        hand = f.read()
    entries = {"ispc8": native.build(p, "ispc8")}
    plain = ispc.translate(p)
    with mock.patch.object(ispc, "translate", lambda _: swap(plain, BUDGET)):
        entries["ispc8 without budget"] = native.build(p, "ispc8")
    entries["hand"] = compiled(hand)
    entries["hand keeping left lanes"] = compiled(swap(hand, KEPT))
    words, pointers, lengths = np.array(scalars, np.uint32), (ctypes.c_void_p * 1)(), np.zeros(1, np.uint32)
    times, expected = {name: [] for name in entries}, None
    for _ in range(args.repeats):
        for name, entry in entries.items():
            out = np.zeros(n, np.uint32)
            begin = time.perf_counter()
            fault = entry(n, words.ctypes.data, pointers, lengths.ctypes.data, out.ctypes.data, 1)
            times[name].append((time.perf_counter() - begin) * 1000)
            expected = out if expected is None else expected
            if fault or not np.array_equal(out, expected):
                raise SystemExit(f"{name}: wrong result")
    report = {name: round(statistics.median(t), 1) for name, t in times.items()}
    print(json.dumps(report))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"median_ms": report, "repeats": args.repeats, "threads": 1}, f, indent=1)


if __name__ == "__main__":
    main()
