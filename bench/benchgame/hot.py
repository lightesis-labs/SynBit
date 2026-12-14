"""SynBit card time with start-up removed: each whole task again in one warm process.

    docker run --rm --gpus all -v bgdata:/data synbit-benchgame python3 bench/benchgame/hot.py
run.py times whole processes, as the Benchmarks Game does; there SynBit pays
Python start-up, opening the card and compiling every time. This runs every
SynBit program of run.TASKS once to get those out of the way, then prints what
a long-running program would pay (min and median of 5 calls, ms: reading the
input, upload, kernels, download and writing to /dev/null).
"""
import contextlib
import importlib
import os
import sys
import time

import run

sys.path.insert(0, os.path.join(run.HERE, "synbit"))

import common  # noqa: E402

REPEATS = 5


def min_median(fn):
    fn()
    times = []
    for _ in range(REPEATS):
        begin = time.perf_counter()
        fn()
        times.append((time.perf_counter() - begin) * 1000)
    return round(min(times), 1), round(sorted(times)[REPEATS // 2], 1)


def call(solve, size, stdin):
    """One run of a program's solve(), reading the file stdin and writing to /dev/null."""
    original = sys.stdin
    with open(stdin or os.devnull) as source, open(os.devnull, "w") as sink:
        sys.stdin = source
        try:
            with contextlib.redirect_stdout(sink):
                solve(size, "gpu", common.Timer())
        finally:
            sys.stdin = original


def main():
    begin = time.perf_counter()
    tiny = common.synbit.compile_source("def k(t: index) -> u32:\n    return u32(t)\n")
    common.synbit.run(tiny, 1, backend="gpu")
    print("open the card + one tiny run, ms:", round((time.perf_counter() - begin) * 1000, 1))

    for task, spec in run.TASKS.items():
        if spec.get("synbit"):
            continue
        solve = importlib.import_module(task).solve
        stdin = run.fasta_file(spec["stdin"]) if "stdin" in spec else None
        print("%s, ms (min, median):" % task, min_median(lambda: call(solve, spec["n"], stdin)), flush=True)


if __name__ == "__main__":
    main()
