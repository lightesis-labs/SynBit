"""Time SynBit's Vulkan backend on lavapipe (Mesa's CPU driver), whole process, against Rust.

    python3 lavapipe.py [--repeats 3]     # inside synbit-benchgame + mesa-vulkan-drivers, without --gpus
"""
import argparse
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench", "benchgame"))

import run as benchgame  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rust-bin", default="/opt/synbit/bin")
    args = parser.parse_args()
    for task in ("mandelbrot", "spectralnorm", "fannkuchredux"):
        size = str(benchgame.TASKS[task]["n"])
        rust = [os.path.join(args.rust_bin, "rust-" + task), size]
        synbit = [sys.executable, os.path.join(benchgame.HERE, "synbit", task + ".py"), size, "--backend", "vulkan"]
        reference, _ = benchgame.output_of(rust, None)
        try:
            output, _ = benchgame.output_of(synbit, None)
            check = benchgame.compare(task, reference, output)
            wall = statistics.median(benchgame.run_once(synbit, subprocess.DEVNULL)[0] for _ in range(args.repeats))
        except RuntimeError as error:
            print(task, "FAILED", str(error)[-600:], flush=True)
            continue
        rust_wall = statistics.median(benchgame.run_once(rust, subprocess.DEVNULL)[0] for _ in range(args.repeats))
        print(task, f"rust {rust_wall:.2f} s, lavapipe {wall:.2f} s", check, flush=True)


if __name__ == "__main__":
    main()
