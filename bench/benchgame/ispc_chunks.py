import os, subprocess, sys, time, statistics

DIR = "/opt/synbit/bench/benchgame/synbit"
RUNNER = ("import os,sys,runpy;from synbit import ispc_cpu;"
          "ispc_cpu.CHUNKS_PER_WORKER=int(os.environ['CH']);sys.argv=sys.argv[1:];"
          "sys.path.insert(0,os.path.dirname(sys.argv[0]));runpy.run_path(sys.argv[0],run_name='__main__')")
TASKS = (("mandelbrot", 16000), ("spectralnorm", 5500), ("fannkuchredux", 12))


def once(name, n, ch):
    env = dict(os.environ, CH=str(ch), SYNBIT_CACHE_DIR="/tmp/cc")
    script = DIR + "/" + name + ".py"
    start = time.perf_counter()
    r = subprocess.run(["python3", "-c", RUNNER, script, str(n), "--backend", "cpu"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, check=True)
    return time.perf_counter() - start, r.stdout


for name, n in TASKS:
    once(name, n, 64)
    ref = None
    out = {}
    for _ in range(2):
        for ch in (64, 16, 4):
            for _ in range(5):
                seconds, data = once(name, n, ch)
                ref = ref or data
                assert data == ref, "output differs"
                out.setdefault(ch, []).append(seconds)
    print(name, {ch: round(statistics.median(v), 3) for ch, v in out.items()}, flush=True)
