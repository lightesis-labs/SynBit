"""Time the native prototype against the official Rust programs (whole process).

    python bench.py [--repeats 5] [--out DIR]        # inside synbit-benchgame, see README.md

Same method as bench/benchgame/run.py, whose helpers are reused: output to
/dev/null, one warm-up run that also checks the output, then the median. Every
native run compiles with gcc again (no cache on disk). Each native output is
compared byte for byte with SynBit on the card, or with SynBit's CPU backend
when --no-gpu is given (slow at full size).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench", "benchgame"))

import run as benchgame  # noqa: E402

MODES = ("scalar", "vector", "ispc8", "ispc16")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--rust-bin", default="/opt/synbit/bin", help="folder with the rust-* programs")
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--out", default=os.path.join(HERE, "results"))
    parser.add_argument("--tasks", nargs="*", default=["mandelbrot", "spectralnorm", "fannkuchredux"])
    parser.add_argument("--name", default="cpu_native.json")
    parser.add_argument("--modes", nargs="*", default=["scalar", "ispc8", "ispc16"], choices=MODES)
    args = parser.parse_args()
    report = {"environment": benchgame.environment(), "repeats": args.repeats, "tasks": {}}
    for task in args.tasks:
        size = str(benchgame.TASKS[task]["n"])
        script = os.path.join(benchgame.HERE, "synbit", task + ".py")
        oracle, _ = benchgame.output_of(
            [sys.executable, script, size, "--backend", "cpu" if args.no_gpu else "gpu"], None)
        rust = [os.path.join(args.rust_bin, "rust-" + task), size]
        reference, _ = benchgame.output_of(rust, None)
        native = {f"native-{mode}": [sys.executable, os.path.join(HERE, "run_bench.py"), mode, task, size]
                  for mode in args.modes}
        entry = report["tasks"][task] = {"n": int(size), "results": {}}
        for name, command in {"rust": rust, **native}.items():
            output, _ = benchgame.output_of(command, None)
            walls, cpus, gcc = [], [], []
            for _ in range(args.repeats):
                timed = command + (["--times"] if name in native else [])
                wall, cpu, stderr = benchgame.run_once(timed, subprocess.DEVNULL)
                walls.append(wall)
                cpus.append(cpu)
                if name in native:
                    gcc.append(float(stderr.decode().split("gcc_ms")[1]))
            result = entry["results"][name] = {
                "wall_s": statistics.median(walls), "wall_all_s": walls, "cpu_s": statistics.median(cpus),
                "against_rust": benchgame.compare(task, reference, output)}
            if gcc:
                result["gcc_ms"] = statistics.median(gcc)
                result["same_bytes_as_synbit"] = output == oracle
            print(task, name, json.dumps({k: v for k, v in result.items() if k != "wall_all_s"}), flush=True)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, args.name), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
