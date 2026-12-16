"""How much faster is the compiled CPU path than the interpreter on this machine?

    python -m synbit setup-cpu          # once: fetch ISPC
    python bench/arm_cpu.py [--repeat 3]

Written for the ARM runner of .github/workflows/cpu-arm.yml, runs on any machine with the
fast path. Runs three Benchmarks Game programs with it off and on, checks that the output is
the same byte for byte, and prints the median kernel time of each. The first run with it on
compiles the kernel and is not counted.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from synbit import ispc_cpu  # noqa: E402

# Sizes that take the interpreter a few seconds on four cores.
TASKS = {"mandelbrot": 4000, "spectralnorm": 2000, "fannkuchredux": 11}


def run(name, size, environment):
    """(output, kernel ms) of one program in a fresh process."""
    program = ROOT / "bench" / "benchgame" / "synbit" / f"{name}.py"
    done = subprocess.run([sys.executable, str(program), str(size), "--backend", "cpu", "--times"],
                          capture_output=True, check=True, env=environment)
    return done.stdout, json.loads(done.stderr.decode().strip().splitlines()[-1])["kernel"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    repeat = parser.parse_args().repeat
    print(f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs; ISPC: {ispc_cpu.status()}")
    failed = False
    print("program            interpreter ms   compiled ms   times faster   same output")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as cache:
        on = dict(os.environ, SYNBIT_CACHE_DIR=cache)
        on.pop("SYNBIT_CPU_ISPC", None)
        off = dict(on, SYNBIT_CPU_ISPC="0")
        for name, size in TASKS.items():
            before = len(os.listdir(cache))
            run(name, size, on)
            compiled = len(os.listdir(cache)) > before
            slow = [run(name, size, off) for _ in range(repeat)]
            fast = [run(name, size, on) for _ in range(repeat)]
            same = len({output for output, _ in slow + fast}) == 1
            a, b = (statistics.median(ms for _, ms in runs) for runs in (slow, fast))
            note = "" if compiled else "   NOT COMPILED"
            print(f"{name + ' ' + str(size):18} {a:14.0f}  {b:12.0f}  {a / b:13.1f}   {same}{note}", flush=True)
            failed = failed or not same or not compiled
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
