"""Benchmarks Game programs: SynBit (card and CPU) against the official Rust and Go.

Runs inside the bench/benchgame/Dockerfile image, so every contender shares
the OS, libraries, CPU and card:
    docker run --rm --gpus all -v "${PWD}/results:/results" synbit-benchgame
Like the Benchmarks Game, each time is a whole process (start-up included)
with its output going to /dev/null and, for knucleotide, regexredux and revcomp,
a FASTA file on stdin. The run that checks the output warms up
caches, then the median of --repeats runs (--slow-repeats when that run took
over --slow seconds); CPU seconds come from the kernel (wait4). The output of each
contender is checked against the official Rust program's output first.
Writes benchgame.json in --out.
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BIN = os.path.join(ROOT, "bin")

DATA = os.environ.get("BENCHGAME_DATA", "/data")

# Sizes are the Benchmarks Game's. "stdin" is a FASTA file made by the official
# fasta program with that many letters (the site does the same). "synbit" is the
# reason SynBit has no program; a task without it runs on the card and on the slow
# SynBit CPU interpreter.
NO_BIGNUM = "needs integers thousands of digits long; the card language has only 32-bit numbers"
TASKS = {
    "binarytrees": {"n": 21, "synbit": "builds and frees millions of small linked nodes (allocation, recursion): "
                                       "the card language has no heap and no recursion"},
    "fannkuchredux": {"n": 12},
    "fasta": {"n": 25000000},
    "knucleotide": {"n": 0, "stdin": 25000000},
    "mandelbrot": {"n": 16000},
    "nbody": {"n": 50000000, "synbit": "5 bodies, 50 million steps that each depend on the last, in 64-bit floats: "
                                      "nothing to run side by side"},
    "pidigits": {"n": 10000, "synbit": "one chain of big-integer arithmetic (GMP), not data-parallel; " + NO_BIGNUM},
    "regexredux": {"n": 0, "stdin": 5000000, "synbit": "regular expressions and string replacement; "
                                                      "the card language has no strings or regex engine"},
    "revcomp": {"n": 0, "stdin": 10000000},
    "spectralnorm": {"n": 5500},
}
# Extra Go builds that change nothing but a hard-coded core count.
GO_VARIANTS = {"fannkuchredux": "go16-fannkuchredux"}


def fasta_file(letters):
    """Path of the FASTA input with that many letters, made by the official Rust fasta if missing."""
    path = os.path.join(DATA, "fasta%dM.txt" % (letters // 1000000))
    if not os.path.exists(path):
        os.makedirs(DATA, exist_ok=True)
        with open(path, "wb") as f:
            subprocess.run([os.path.join(BIN, "rust-fasta"), str(letters)], stdout=f, check=True)
    return path


def contenders(task, spec):
    script = os.path.join(HERE, "synbit", task + ".py")
    size = str(spec["n"])
    found = {"rust": [os.path.join(BIN, "rust-" + task), size],
             "go": [os.path.join(BIN, "go-" + task), size]}
    if task in GO_VARIANTS:
        found["go-16-procs"] = [os.path.join(BIN, GO_VARIANTS[task]), size]
    if spec.get("synbit") is None:
        for backend in ("gpu", "cpu"):
            found["synbit-" + backend] = [sys.executable, script, size, "--backend", backend]
    return found


def run_once(command, stdout, stdin=None):
    """Wall seconds, CPU seconds (user + system) and stderr of one process."""
    begin = time.perf_counter()
    with open(stdin, "rb") if stdin else open(os.devnull, "rb") as source:
        process = subprocess.Popen(command, stdin=source, stdout=stdout, stderr=subprocess.PIPE)
        stderr = process.stderr.read()
        _, status, usage = os.wait4(process.pid, 0)
        wall = time.perf_counter() - begin
        process.returncode = os.waitstatus_to_exitcode(status)
    if process.returncode != 0:
        raise RuntimeError("%s failed (%d): %s" % (command, process.returncode, stderr.decode(errors="replace")))
    return wall, usage.ru_utime + usage.ru_stime, stderr


def output_of(command, stdin):
    """stdout and wall seconds of one run (the output goes to a file, not /dev/null)."""
    with tempfile.TemporaryFile() as out:
        wall, _, _ = run_once(command, out, stdin)
        out.seek(0)
        return out.read(), wall


def compare(task, reference, output):
    """How the output differs from the official one; exact match is {"same": True}."""
    if output == reference:
        return {"same": True}
    if task == "mandelbrot":
        header = reference.index(b"\n", 3) + 1
        if output[:header] != reference[:header] or len(output) != len(reference):
            return {"same": False, "note": "different header or size"}
        a = int.from_bytes(reference[header:], "big")
        b = int.from_bytes(output[header:], "big")
        pixels = (len(reference) - header) * 8
        diff = bin(a ^ b).count("1")
        return {"same": False, "pixels_differ": diff, "pixels": pixels, "share": diff / pixels}
    if task == "spectralnorm":
        return {"same": False, "value": output.decode().strip(), "official": reference.decode().strip(),
                "abs_diff": abs(float(output) - float(reference))}
    return {"same": False, "size": len(output), "official_size": len(reference),
            "first_difference": next((i for i, (a, b) in enumerate(zip(output, reference)) if a != b),
                                     min(len(output), len(reference))),
            "value": output[:300].decode(errors="replace"), "official": reference[:300].decode(errors="replace")}


def measure(command, repeats, phases, stdin):
    walls, cpus, split = [], [], []
    for _ in range(repeats):
        wall, cpu, stderr = run_once(command + (["--times"] if phases else []), subprocess.DEVNULL, stdin)
        walls.append(wall)
        cpus.append(cpu)
        if phases:
            split.append(json.loads(stderr.decode().strip().splitlines()[-1]))
    result = {"wall_s": statistics.median(walls), "wall_all_s": walls, "cpu_s": statistics.median(cpus)}
    if split:
        result["phases_ms"] = {k: statistics.median(s[k] for s in split) for k in split[0]}
    return result


def tool_version(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError) as e:
        return "unavailable: %s" % e


def environment():
    with open("/proc/cpuinfo") as f:
        cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    import numpy
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "kernel": platform.release(),
            "os": tool_version(["sh", "-c", ". /etc/os-release && echo $PRETTY_NAME"]),
            "rustc": tool_version(["rustc", "--version"]), "go": tool_version(["go", "version"]),
            "python": platform.python_version(), "numpy": numpy.__version__,
            "gpu": tool_version(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(ROOT, "results"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--slow-repeats", type=int, default=1, help="repeats for runs over --slow seconds")
    parser.add_argument("--slow", type=float, default=20.0)
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    args = parser.parse_args()
    report = {"environment": environment(), "repeats": args.repeats, "tasks": {}}
    print(json.dumps(report["environment"], indent=1), flush=True)
    for task in args.tasks:
        spec = TASKS[task]
        commands = contenders(task, spec)
        stdin = fasta_file(spec["stdin"]) if "stdin" in spec else None
        reference, _ = output_of(commands["rust"], stdin)
        entry = report["tasks"][task] = {"n": spec["n"], "stdin_letters": spec.get("stdin"), "results": {}}
        if spec.get("synbit"):
            entry["synbit_not_done"] = spec["synbit"]
            print("%-14s synbit: not done - %s" % (task, spec["synbit"]), flush=True)
        for name, command in commands.items():
            output, first = output_of(command, stdin)
            check = compare(task, reference, output)
            repeats = args.slow_repeats if first > args.slow else args.repeats
            result = measure(command, repeats, name.startswith("synbit"), stdin)
            result["repeats"] = repeats
            result["check"] = check
            entry["results"][name] = result
            print("%-14s %-11s %8.3f s wall %8.2f s cpu  %s" % (task, name, result["wall_s"], result["cpu_s"],
                                                              json.dumps(check)), flush=True)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "benchgame.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
