"""Run one of bench/benchgame/synbit/*.py with its kernels compiled to native CPU code.

    python run_bench.py {scalar|vector|ispc8|ispc16} {mandelbrot|spectralnorm|fannkuchredux} N [--times]

Same command line, algorithm and output as the SynBit program; only synbit.run is
replaced. --times also prints the time gcc took.
"""
import functools
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = os.path.join(HERE, "..", "..", "bench", "benchgame", "synbit")

import native  # noqa: E402
import synbit  # noqa: E402


def main():
    mode, task, *rest = sys.argv[1:]
    synbit.run = functools.partial(native.run, mode=mode)
    sys.path.insert(0, PROGRAMS)
    sys.argv = [os.path.join(PROGRAMS, task + ".py"), *rest, "--backend", "cpu"]
    runpy.run_path(sys.argv[0], run_name="__main__")
    if "--times" in rest:
        print(f"gcc_ms {native.compile_seconds * 1000:.0f}", file=sys.stderr)


if __name__ == "__main__":
    main()
