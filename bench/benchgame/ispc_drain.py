"""Piece hand-out in Python (old) or in compiled code (new), same machine, interleaved runs.

    python bench/benchgame/ispc_drain.py [repeats]       # Windows or Linux; needs ISPC
Settings: "py16" = one Python call per piece, 16 pieces per worker (the setting before 14/12);
"nat16/64/256" = the compiled code takes the pieces, that many per worker.
"""
import json, os, statistics, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ("import os,sys,runpy;from synbit import ispc_cpu;s=os.environ['SET'];"
          "ispc_cpu.NATIVE_DRAIN=s.startswith('nat');"
          "n=int(s[3:]);ispc_cpu.CHUNKS_PER_WORKER=n if s.startswith('py') else ispc_cpu.CHUNKS_PER_WORKER;"
          "ispc_cpu.DRAIN_CHUNKS_PER_WORKER=n;sys.argv=sys.argv[1:];"
          "sys.path.insert(0,os.path.dirname(sys.argv[0]));runpy.run_path(sys.argv[0],run_name='__main__')")
TASKS = (("mandelbrot", 16000), ("spectralnorm", 5500), ("fannkuchredux", 12))
SETTINGS = ("py16", "nat16", "nat64", "nat256")


def once(name, n, setting, cache):
    env = dict(os.environ, SET=setting, SYNBIT_CACHE_DIR=cache, PYTHONPATH=str(ROOT))
    start = time.perf_counter()
    with tempfile.TemporaryFile() as out:
        done = subprocess.run([sys.executable, "-c", RUNNER, str(ROOT / "bench/benchgame/synbit" / f"{name}.py"), str(n),
                        "--backend", "cpu", "--times"], stdout=out, stderr=subprocess.PIPE, env=env, check=True)
        seconds = time.perf_counter() - start
        out.seek(0)
        return seconds, out.read(), json.loads(done.stderr.decode().strip().splitlines()[-1])['kernel']


repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 5
with tempfile.TemporaryDirectory() as cache:
    for name, n in TASKS:
        once(name, n, "py16", cache)  # builds the kernel
        ref, times, kernel = None, {s: [] for s in SETTINGS}, {s: [] for s in SETTINGS}
        for _ in range(repeats):
            for s in SETTINGS:
                seconds, data, ms = once(name, n, s, cache)
                ref = ref or data
                assert data == ref, f"{name}: output differs in {s}"
                times[s].append(seconds)
                kernel[s].append(ms)
        print(name, n, 'whole process s', {s: round(statistics.median(v), 3) for s, v in times.items()},
              'kernel ms', {s: round(statistics.median(v)) for s, v in kernel.items()}, flush=True)
