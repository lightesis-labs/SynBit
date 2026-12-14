"""Shared command line for the SynBit Benchmarks Game programs.

    python <program>.py N [--backend gpu|cpu|vulkan] [--times]

The answer goes to stdout exactly like the official programs. --times prints
the time of each phase (ms) as one JSON line on stderr, so run.py can split
the whole-process time into start-up, compiling, kernel and output.
"""
import argparse
import json
import os
import sys
import time
from contextlib import contextmanager

START = time.perf_counter()
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if os.path.isdir(os.path.join(ROOT, "synbit")):
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

import synbit  # noqa: E402


class Timer:
    def __init__(self):
        self.ms = {"start": (time.perf_counter() - START) * 1000}

    @contextmanager
    def __call__(self, phase):
        begin = time.perf_counter()
        try:
            yield
        finally:
            self.ms[phase] = self.ms.get(phase, 0.0) + (time.perf_counter() - begin) * 1000


_PROGRAMS = {}


def run_kernel(source, n, scalars, arrays, backend, timer):
    """Compile once per source, run n threads, return the u32 results."""
    if source not in _PROGRAMS:
        with timer("compile"):
            _PROGRAMS[source] = synbit.compile_source(source)
    with timer("kernel"):
        return synbit.run(_PROGRAMS[source], n, scalars=scalars, arrays=arrays, backend=backend)


def as_u32(values):
    """f32/i32 NumPy array as the uint32 words SynBit passes."""
    return np.ascontiguousarray(values).view(np.uint32)


def main(solve):
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int)
    parser.add_argument("--backend", default="gpu", choices=("gpu", "cpu", "vulkan"))
    parser.add_argument("--times", action="store_true")
    args = parser.parse_args()
    timer = Timer()
    solve(args.n, args.backend, timer)
    sys.stdout.flush()
    timer.ms["total"] = (time.perf_counter() - START) * 1000
    if args.times:
        print(json.dumps({k: round(v, 2) for k, v in timer.ms.items()}), file=sys.stderr)
