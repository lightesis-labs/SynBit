"""Head-to-head: the same jobs on SynBit, Taichi, Warp, Numba, NumPy and hand-written CUDA.

The competitors live in their own environment, so the project's stays clean:
    py -V:Astral/CPython3.12.12 -m venv .venv-duel
    .venv-duel\\Scripts\\python -m pip install numpy taichi warp-lang numba nvidia-cuda-nvrtc-cu12
    .venv-duel\\Scripts\\python bench\\duel_bench.py
Every contender runs in a process of its own with kernel caches off. Writes results/duel.{md,json}.

Times (ms, median after one warm-up):
    first  build the kernel and get the first answer (runtime already started)
    hot    inputs already on the device: start the kernel and wait for it
    call   NumPy arrays in, NumPy result out

Each table cell is the median of the rounds with the lowest and highest round in brackets.
Same amount of work in `hot`: "SynBit, bare kernel", Taichi, Warp and hand-written CUDA reuse one output
array, launch and wait. "SynBit CUDA/Vulkan" goes through the session (new result and free per call), so
its `hot` is what a user of the session pays, not a like-for-like kernel comparison.
Before every run the machine must be quiet (--max-gpu, --max-cpu); a run that had to start on a busy
machine is counted and the report says its numbers are not fit for citing.
"""
import argparse
import inspect
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from importlib import metadata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]

import kernels  # noqa: E402
from run_bench import measure  # noqa: E402

SEED = 2026
REPEATS = 7
SMALL_REPEATS = 200
SIDE, LIMIT = 2048, 1000
TABLE, QUERIES = 1 << 24, 1 << 22
LONG, SHORT = 1 << 24, 1 << 10
WORKLOADS = ("mandel", "lookup", "saxpy", "sum", "small")
TITLES = {"mandel": f"Mandelbrot {SIDE}x{SIDE}, {LIMIT} rounds (pure computing)",
          "lookup": "4 million binary searches in 16 million values (random memory reads)",
          "saxpy": "a*x+y over 16 million numbers (memory bound)",
          "sum": "Sum of 16 million integers",
          "small": f"a*x+y over {SHORT} numbers (cost of one call)"}


def inputs():
    rng = np.random.default_rng(SEED)
    return {"table": np.sort(rng.integers(0, 2**30, TABLE, dtype=np.int32)),
            "queries": rng.integers(0, 2**30, QUERIES, dtype=np.int32),
            "x": rng.random(LONG, dtype=np.float32), "y": rng.random(LONG, dtype=np.float32),
            "v": rng.integers(-100, 100, LONG, dtype=np.int32)}


MANDEL_ARGS = (SIDE, -2.0, -1.5, 3.0 / SIDE, 3.0 / SIDE, LIMIT)
A = 2.5


def arguments(name, data):
    """(thread count, arrays in, scalars after them, result dtype) of one kernel workload."""
    if name == "mandel":
        return SIDE * SIDE, [], list(MANDEL_ARGS), np.int32
    if name == "lookup":
        return QUERIES, [data["table"], data["queries"]], [], np.int32
    n = SHORT if name == "small" else LONG
    return n, [data["x"][:n], data["y"][:n]], [A], np.float32


def mandel_reference():
    """Independent float32 answer, one operation at a time."""
    width, x0, y0, step_x, step_y, limit = MANDEL_ARGS
    t = np.arange(width * width)
    cx = np.float32(x0) + (t % width).astype(np.float32) * np.float32(step_x)
    cy = np.float32(y0) + (t // width).astype(np.float32) * np.float32(step_y)
    x, y = np.zeros_like(cx), np.zeros_like(cy)
    result = np.zeros(t.size, np.int32)
    alive = t
    for _ in range(limit):
        inside = x * x + y * y <= np.float32(4.0)
        alive, x, y, cx, cy = alive[inside], x[inside], y[inside], cx[inside], cy[inside]
        if not alive.size:
            break
        x, y = x * x - y * y + cx, np.float32(2.0) * x * y + cy
        result[alive] += 1
    return result


def references(data):
    return {"mandel": mandel_reference(),
            "lookup": np.searchsorted(data["table"], data["queries"]).astype(np.int32),
            "saxpy": np.float32(A) * data["x"] + data["y"],
            "sum": np.array([data["v"].sum(dtype=np.int32)]),
            "small": np.float32(A) * data["x"][:SHORT] + data["y"][:SHORT]}


# ---- contenders ----------------------------------------------------------------------
# Each returns {"hot": (run, read), "call": run_returning_result}; either may be absent.

SAXPY = """def saxpy(i: index, x: f32s, y: f32s, a: f32) -> f32:
    return a * x[i] + y[i]
"""


def synbit_sources():
    return {"mandel": inspect.getsource(kernels.mandelbrot), "lookup": inspect.getsource(kernels.lookup),
            "saxpy": SAXPY, "small": SAXPY}


class SynBit:
    def __init__(self, backend="gpu"):
        from synbit import agent, blocks, rust_core
        self.backend, self.blocks, self.core = backend, blocks, rust_core
        self.session = agent.Session(resident_bytes=2 << 30)
        warm = self.core.compile_source("def warm(i: index) -> u32:\n    return u32(i)\n")
        self.core.run(warm, 8, backend=backend)
        self.session.run("def warm(i: index) -> u32:\n    return u32(i)\n", 8, (), backend, False, False)

    def sum(self, data):
        flow, values = self.blocks.Flow("i32"), data["v"]
        held, last = self.blocks.put(values, self.backend), [None]

        def hot():
            last[0] = flow.reduce(held, "add")

        return {"hot": (hot, lambda: np.array([last[0]])),
                "call": lambda: np.array([flow.reduce(values, "add", backend=self.backend)])}

    def workload(self, name, data):
        if name == "sum":
            return self.sum(data)
        n, arrays, scalars, dtype = arguments(name, data)
        source, last = synbit_sources()[name], []
        program = self.core.compile_source(source)
        kinds = {np.dtype(np.int32): "i32", np.dtype(np.float32): "f32"}
        handles = []

        def call():
            out = self.core.run(program, n, scalars, [a.view(np.uint32) for a in arrays], backend=self.backend)
            return out.view(dtype)

        def hot():
            if not handles:
                handles.extend(self.session.put(a, kinds[a.dtype])["h"] for a in arrays)
            if last:
                self.session.free([last.pop()])      # also forgets the cached answer
            reply = self.session.run(source, n, handles + scalars, self.backend, verify=False, stats=False)
            if not reply["ok"] or reply["cached"]:
                raise RuntimeError(f"not a real run: {reply}")
            last.append(reply["out"])

        return {"hot": (hot, lambda: self.session.read(last[0])), "call": call}


class SynBitKernel:
    """SynBit without the session around it: launch and wait, as bench/run_bench.py does."""

    def __init__(self):
        from synbit import rust_core
        from synbit.backends import Runner
        from synbit.cuda import Gpu
        self.gpu, self.core, self.runner = Gpu(), rust_core, Runner

    def workload(self, name, data):
        if name == "sum":
            return {}
        n, arrays, scalars, dtype = arguments(name, data)
        runner = self.runner(self.gpu, self.core.compile_source(synbit_sources()[name]))
        held = [(self.gpu.alloc(a.nbytes).upload(a), a.size) for a in arrays]
        out = self.gpu.alloc(4 * n)

        def hot():
            runner.reset_status()
            runner.launch(n, out, scalars, held)
            runner.check()

        return {"hot": (hot, lambda: out.download(n).view(dtype))}


HAND = """
typedef unsigned int u32;
extern "C" __global__ void saxpy(float *out, u32 count, const float *x, const float *y, float a) {
  u32 t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < count) out[t] = a * x[t] + y[t];
}
"""


class HandCuda:
    """The ceiling: CUDA C++ written for the job, no bounds checks."""

    def __init__(self):
        from synbit.cuda import Gpu
        self.gpu = Gpu()
        with open(os.path.join(HERE, "handwritten.cu"), encoding="utf8") as f:
            source = f.read()
        self.fns = {"mandel": self.gpu.compile(source, "mandel"), "lookup": self.gpu.compile(source, "lookup")}
        self.fns["saxpy"] = self.fns["small"] = self.gpu.compile(HAND, "saxpy")

    def workload(self, name, data):
        import ctypes as C
        if name == "sum":
            return {}
        n, arrays, scalars, dtype = arguments(name, data)
        held = [self.gpu.alloc(a.nbytes).upload(a) for a in arrays]
        out = self.gpu.alloc(4 * n)
        u32, i32, f32 = C.c_uint32, C.c_int32, C.c_float
        if name == "mandel":
            args = [out, u32(n), i32(SIDE), *(f32(v) for v in MANDEL_ARGS[1:5]), i32(LIMIT)]
        elif name == "lookup":
            args = [out, u32(n), held[0], u32(TABLE), held[1]]
        else:
            args = [out, u32(n), *held, f32(A)]

        def hot():
            self.gpu.launch(self.fns[name], n, args)
            self.gpu.sync()

        return {"hot": (hot, lambda: out.download(n, dtype))}


class Taichi:
    def __init__(self, arch="cuda", fast_math=True):
        import taichi as ti
        ti.init(arch=getattr(ti, arch), offline_cache=False, fast_math=fast_math)
        if ti.lang.impl.current_cfg().arch != getattr(ti, arch):
            raise RuntimeError(f"taichi did not start on {arch}")
        self.ti = ti

        @ti.kernel
        def warm():
            pass

        warm()

    def kernel(self, name):
        ti = self.ti
        read, out_i, out_f = (ti.types.ndarray(dtype=ti.i32), ti.types.ndarray(dtype=ti.i32),
                              ti.types.ndarray(dtype=ti.f32))
        if name == "mandel":
            @ti.kernel
            def mandel(out: out_i, width: ti.i32, x0: ti.f32, y0: ti.f32, step_x: ti.f32, step_y: ti.f32,
                       limit: ti.i32):
                for t in range(out.shape[0]):
                    cx = x0 + ti.cast(t % width, ti.f32) * step_x
                    cy = y0 + ti.cast(t // width, ti.f32) * step_y
                    x, y, n = 0.0, 0.0, 0
                    while n < limit and x * x + y * y <= 4.0:
                        x, y = x * x - y * y + cx, 2.0 * x * y + cy
                        n += 1
                    out[t] = n
            return lambda out, arrays, scalars: mandel(out, *scalars)
        if name == "lookup":
            @ti.kernel
            def lookup(out: out_i, table: read, queries: read):
                for q in range(out.shape[0]):
                    target, lo, hi = queries[q], 0, table.shape[0]
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        if table[mid] < target:
                            lo = mid + 1
                        else:
                            hi = mid
                    out[q] = lo
            return lambda out, arrays, scalars: lookup(out, *arrays)

        @ti.kernel
        def saxpy(out: out_f, x: out_f, y: out_f, a: ti.f32):
            for i in range(out.shape[0]):
                out[i] = a * x[i] + y[i]
        return lambda out, arrays, scalars: saxpy(out, *arrays, *scalars)

    def held(self, array):
        ti = self.ti
        kind = ti.i32 if array.dtype == np.int32 else ti.f32
        stored = ti.ndarray(kind, array.size)
        stored.from_numpy(array)
        return stored

    def sum(self, data):
        ti = self.ti

        @ti.kernel
        def total(values: ti.types.ndarray(dtype=ti.i32)) -> ti.i32:
            s = 0
            for i in range(values.shape[0]):
                s += values[i]
            return s

        stored, last = [], [None]

        def hot():
            if not stored:
                stored.append(self.held(data["v"]))
            last[0] = total(stored[0])

        return {"hot": (hot, lambda: np.array([last[0]])), "call": lambda: np.array([total(data["v"])])}

    def workload(self, name, data):
        if name == "sum":
            return self.sum(data)
        n, arrays, scalars, dtype = arguments(name, data)
        kernel = self.kernel(name)
        stored, out = [], []

        def hot():
            if not out:
                stored.extend(self.held(a) for a in arrays)
                out.append(self.ti.ndarray(self.ti.i32 if dtype == np.int32 else self.ti.f32, n))
            kernel(out[0], stored, scalars)
            self.ti.sync()

        def call():
            result = np.empty(n, dtype)
            kernel(result, arrays, scalars)
            self.ti.sync()
            return result

        return {"hot": (hot, lambda: out[0].to_numpy()), "call": call}


class Warp:
    def __init__(self):
        import warp as wp
        wp.config.kernel_cache_dir = tempfile.mkdtemp(prefix="duel_warp_")
        wp.config.quiet = True
        wp.init()
        wp.zeros(8, dtype=wp.int32, device="cuda")
        self.wp = wp

    def kernel(self, name):
        wp = self.wp
        if name == "mandel":
            @wp.kernel(module="unique")
            def mandel(out: wp.array(dtype=wp.int32), width: wp.int32, x0: wp.float32, y0: wp.float32,
                       step_x: wp.float32, step_y: wp.float32, limit: wp.int32):
                t = wp.tid()
                cx = x0 + wp.float32(t % width) * step_x
                cy = y0 + wp.float32(t // width) * step_y
                x = float(0.0)    # float()/int() make loop variables; a literal is a constant in Warp
                y = float(0.0)
                n = int(0)
                while n < limit and x * x + y * y <= 4.0:
                    nx = x * x - y * y + cx
                    y = 2.0 * x * y + cy
                    x = nx
                    n += 1
                out[t] = n
            return mandel, lambda out, arrays, scalars: [out, *scalars]
        if name == "lookup":
            @wp.kernel(module="unique")
            def lookup(out: wp.array(dtype=wp.int32), table: wp.array(dtype=wp.int32),
                       queries: wp.array(dtype=wp.int32)):
                q = wp.tid()
                target = queries[q]
                lo = int(0)
                hi = int(table.shape[0])
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if table[mid] < target:
                        lo = mid + 1
                    else:
                        hi = mid
                out[q] = lo
            return lookup, lambda out, arrays, scalars: [out, *arrays]

        @wp.kernel(module="unique")
        def saxpy(out: wp.array(dtype=wp.float32), x: wp.array(dtype=wp.float32),
                  y: wp.array(dtype=wp.float32), a: wp.float32):
            i = wp.tid()
            out[i] = a * x[i] + y[i]
        return saxpy, lambda out, arrays, scalars: [out, *arrays, *scalars]

    def workload(self, name, data):
        if name == "sum":     # warp.utils.array_sum takes floating-point arrays only
            return {}
        wp = self.wp
        n, arrays, scalars, dtype = arguments(name, data)
        kernel, order = self.kernel(name)
        kinds = {np.dtype(np.int32): wp.int32, np.dtype(np.float32): wp.float32}
        stored, out = [], []

        def send():
            return [wp.array(a, dtype=kinds[a.dtype], device="cuda") for a in arrays]

        def launch(result, held):
            wp.launch(kernel, dim=n, inputs=order(result, held, scalars), device="cuda")

        def hot():
            if not out:
                stored.extend(send())
                out.append(wp.empty(n, dtype=kinds[np.dtype(dtype)], device="cuda"))
            launch(out[0], stored)
            wp.synchronize_device("cuda")

        def call():
            result = wp.empty(n, dtype=kinds[np.dtype(dtype)], device="cuda")
            launch(result, send())
            return result.numpy()

        return {"hot": (hot, lambda: out[0].numpy()), "call": call}


class Numba:
    """Compiled Python on all CPU threads; data never leaves the host, so only `call` exists."""

    def __init__(self):
        import numba
        self.numba = numba

    def workload(self, name, data):
        njit, prange = self.numba.njit, self.numba.prange
        if name == "sum":
            @njit(parallel=True)
            def total(v):
                s = 0
                for i in prange(v.size):
                    s += v[i]
                return s

            return {"call": lambda: np.array([total(data["v"])]).astype(np.int32)}
        n, arrays, scalars, dtype = arguments(name, data)
        if name == "mandel":
            @njit(parallel=True)
            def mandel(out, width, x0, y0, step_x, step_y, limit):
                two = np.float32(2.0)
                for t in prange(out.size):
                    cx = x0 + np.float32(t % width) * step_x
                    cy = y0 + np.float32(t // width) * step_y
                    x = y = np.float32(0.0)
                    n = 0
                    while n < limit and x * x + y * y <= 4.0:
                        x, y = x * x - y * y + cx, two * x * y + cy
                        n += 1
                    out[t] = n

            typed = [scalars[0], *(np.float32(v) for v in scalars[1:5]), scalars[5]]
            run = lambda out: mandel(out, *typed)    # noqa: E731
        elif name == "lookup":
            @njit(parallel=True)
            def lookup(out, table, queries):
                for q in prange(out.size):
                    target, lo, hi = queries[q], 0, table.size
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        if table[mid] < target:
                            lo = mid + 1
                        else:
                            hi = mid
                    out[q] = lo

            run = lambda out: lookup(out, *arrays)    # noqa: E731
        else:
            @njit(parallel=True)
            def saxpy(out, x, y, a):
                for i in prange(out.size):
                    out[i] = a * x[i] + y[i]

            run = lambda out: saxpy(out, *arrays, np.float32(A))    # noqa: E731

        def call():
            out = np.empty(n, dtype)
            run(out)
            return out

        return {"call": call}


class NumPy:
    """The one-thread baseline, where a vectorised form exists."""

    def workload(self, name, data):
        if name == "mandel":
            return {}
        if name == "lookup":
            return {"call": lambda: np.searchsorted(data["table"], data["queries"]).astype(np.int32)}
        if name == "sum":
            return {"call": lambda: np.array([data["v"].sum(dtype=np.int32)])}
        n, (x, y), _, _ = arguments(name, data)
        return {"call": lambda: np.float32(A) * x + y}


CONTENDERS = {
    "handcuda": ("CUDA written by hand", HandCuda, ()),
    "synbit-kernel": ("SynBit, bare kernel", SynBitKernel, ()),
    "synbit": ("SynBit CUDA", SynBit, ("gpu",)),
    "taichi": ("Taichi CUDA", Taichi, ("cuda",)),
    "taichi-strict": ("Taichi CUDA, fast_math off", Taichi, ("cuda", False)),
    "warp": ("Warp CUDA", Warp, ()),
    "synbit-vulkan": ("SynBit Vulkan", SynBit, ("vulkan",)),
    "taichi-vulkan": ("Taichi Vulkan", Taichi, ("vulkan",)),
    "numba": ("Numba CPU", Numba, ()),
    "numpy": ("NumPy CPU (1 thread)", NumPy, ()),
}


# ---- one contender, one process -------------------------------------------------------
def wrong_values(got, want):
    got = np.asarray(got)
    if got.shape != want.shape:
        return int(want.size)
    return int(np.count_nonzero(got != want))


def keep_full_speed():
    """Windows slows a background process after a few seconds of load (EcoQoS); opt out."""
    if os.name != "nt":
        return
    import ctypes as C
    from ctypes import wintypes as W
    kernel32 = C.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = W.HANDLE
    kernel32.SetProcessInformation.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD]
    state = (W.ULONG * 3)(1, 1, 0)    # version, control execution speed, throttling off
    kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4, C.byref(state), C.sizeof(state))


def cpu_load(seconds=1.0):
    """Percent of all CPU cores in use over `seconds`, or None where it cannot be read."""
    if os.name != "nt":
        time.sleep(seconds)
        return 100.0 * os.getloadavg()[0] / os.cpu_count() if hasattr(os, "getloadavg") else None
    import ctypes as C

    def read():
        idle, kernel, user = C.c_uint64(), C.c_uint64(), C.c_uint64()
        C.windll.kernel32.GetSystemTimes(C.byref(idle), C.byref(kernel), C.byref(user))
        return idle.value, kernel.value + user.value    # kernel time includes idle time

    idle, total = read()
    time.sleep(seconds)
    idle2, total2 = read()
    return 100.0 * (1 - (idle2 - idle) / max(total2 - total, 1))


def gpu_load():
    """(percent busy, MiB in use) of the first card."""
    done = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                           "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    busy, used = done.stdout.strip().split(",")
    return float(busy), int(used)


def wait_until_quiet(max_gpu, max_cpu, wait):
    """Three quiet samples in a row, or give up after `wait` seconds. Returns the last sample."""
    deadline, quiet = time.monotonic() + wait, 0
    while True:
        cpu = cpu_load()
        busy, used = gpu_load()
        ok = busy <= max_gpu and (cpu is None or cpu <= max_cpu)
        quiet = quiet + 1 if ok else 0
        if quiet >= 3 or (not ok and time.monotonic() >= deadline):
            return {"gpu": busy, "gpu_mib": used, "cpu": None if cpu is None else round(cpu, 1),
                    "quiet": quiet >= 3}


def contend(key, workloads, reference_file):
    keep_full_speed()
    _, cls, extra = CONTENDERS[key]
    want = np.load(reference_file)
    data = inputs()
    contender = cls(*extra)
    rows = {}
    for name in workloads:
        repeats = SMALL_REPEATS if name == "small" else REPEATS
        try:
            row = {}
            start = time.perf_counter()
            ways = contender.workload(name, data)
            if not ways:
                continue
            if "call" in ways:
                first = ways["call"]()
            else:
                ways["hot"][0]()
                first = ways["hot"][1]()
            row["first"] = (time.perf_counter() - start) * 1000
            row["wrong"] = wrong_values(first, want[name])
            if "hot" in ways:
                run, read = ways["hot"]
                row["hot"] = measure(run, repeats=repeats)
                row["wrong"] = max(row["wrong"], wrong_values(read(), want[name]))
            if "call" in ways:
                last = [None]

                def answer(call=ways["call"], last=last):
                    last[0] = call()

                row["call"] = measure(answer, repeats=repeats)
                row["wrong"] = max(row["wrong"], wrong_values(last[0], want[name]))
        except Exception as error:      # one failing job is a result to report, not the end of the duel
            row = {"error": f"{type(error).__name__}: {error}"}
        rows[name] = row
        print(f"{key:14s} {name:7s} {row}", file=sys.stderr, flush=True)
    return rows


# ---- the whole duel -------------------------------------------------------------------
def environment():
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu,memory.used",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    versions = {}
    for package in ("numpy", "taichi", "warp-lang", "numba"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    return {"gpu": smi, "cpu": platform.processor(), "threads": os.cpu_count(), "commit": commit,
            "os": platform.platform(),
            "python": platform.python_version(), "versions": versions, "seed": SEED}


def cell(row, column):
    if column not in row:
        return "-"
    low, high = row["spread"][column]
    return f"{row[column]:.3g} ({low:.3g}–{high:.3g})"


def report(data, path):
    env = data["environment"]
    busy = sum(not run["quiet"] for run in data["runs"])
    state = (f"**{busy} of {len(data['runs'])} runs started on a busy machine: do not cite these numbers.**"
             if busy else f"All {len(data['runs'])} runs started on a quiet machine.")
    lines = ["# SynBit head-to-head", "", state, "",
             f"Quiet means card at most {data['max_gpu']}% busy and CPU at most {data['max_cpu']}% before the run "
             "(load that arrives during a run is not detected).",
             "Cells: median over the rounds (lowest–highest round). For like-for-like `hot`, compare",
             "\"SynBit, bare kernel\" with Taichi, Warp and hand-written CUDA: each reuses one output and waits.",
             "\"SynBit CUDA/Vulkan\" includes the session's new result and free on every call.", "",
             f"GPU (name, driver, load, memory in use at start): {env['gpu']}. CPU threads: {env['threads']}.",
             f"Python {env['python']}; " + ", ".join(f"{k} {v}" for k, v in env["versions"].items()) +
             f". Seed {env['seed']}. Code {env['commit']}. {env['os']}. {data['rounds']} runs of each contender. "
             "Reproduce: see `bench/duel_bench.py`.", "",
             "ms, lower is better. `first`: build the kernel and get the first answer. `hot`: data already on",
             "the device. `call`: NumPy in, NumPy out. `wrong`: values that differ from the NumPy reference.",
             "A missing contender has no built-in way to do that job (Warp sums floating point only).", ""]
    for name, title in TITLES.items():
        rows = {key: found[name] for key, found in data["results"].items() if name in found}
        if not rows:
            continue
        lines += [f"## {title}", "", "| Contender | first | hot | call | wrong |", "|---|---:|---:|---:|---:|"]
        for key, row in rows.items():
            if "error" in row:
                lines.append(f"| {CONTENDERS[key][0]} | failed: {row['error'].splitlines()[0]} | | | |")
                continue
            cells = [cell(row, c) for c in ("first", "hot", "call")]
            lines.append(f"| {CONTENDERS[key][0]} | {cells[0]} | {cells[1]} | {cells[2]} | {row['wrong']} |")
        lines.append("")
    with open(path, "w", encoding="utf8") as f:
        f.write("\n".join(lines))


def middle(rounds):
    """One row per workload from several runs of a contender: median and range of each time."""
    rows = {}
    for name in rounds[0]:
        found = [r[name] for r in rounds]
        failed = [row for row in found if "error" in row]
        if failed:
            rows[name] = failed[0]
            continue
        times = {key: [row[key] for row in found] for key in found[0] if key != "wrong"}
        rows[name] = {key: float(np.median(values)) for key, values in times.items()}
        rows[name]["wrong"] = max(row["wrong"] for row in found)
        rows[name]["spread"] = {key: [min(values), max(values)] for key, values in times.items()}
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=5, help="runs of each contender; median and range")
    parser.add_argument("--max-gpu", type=float, default=15, help="card load (%%) above which a run waits")
    parser.add_argument("--max-cpu", type=float, default=20, help="CPU load (%%) above which a run waits")
    parser.add_argument("--wait", type=float, default=60, help="longest wait for a quiet machine per run, s")
    parser.add_argument("--only", nargs="+", choices=CONTENDERS, default=list(CONTENDERS))
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "duel"), help="path without extension")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--reference", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(contend(args.child, args.workloads, args.reference)))
        return
    if args.rounds < 1:
        parser.error("--rounds needs at least 1")
    data = {"environment": environment(), "rounds": args.rounds, "max_gpu": args.max_gpu,
            "max_cpu": args.max_cpu, "runs": [], "results": {}}
    with tempfile.TemporaryDirectory(prefix="duel_") as folder:
        reference_file = os.path.join(folder, "reference.npz")
        np.savez(reference_file, **references(inputs()))
        found = {key: [] for key in args.only}
        for turn in range(args.rounds):     # every other round runs backwards, so drift hits all alike
            for key in args.only[::-1 if turn % 2 else 1]:
                load = wait_until_quiet(args.max_gpu, args.max_cpu, args.wait)
                data["runs"].append({"contender": key, "turn": turn, **load})
                print(f"round {turn + 1} {key}: {load}", file=sys.stderr, flush=True)
                done = subprocess.run(
                    [sys.executable, os.path.abspath(__file__), "--child", key, "--reference", reference_file,
                     "--workloads", *args.workloads],
                    stdout=subprocess.PIPE, text=True, env={**os.environ, "CUDA_CACHE_DISABLE": "1"})
                if done.returncode:
                    raise SystemExit(f"{key} stopped with exit code {done.returncode}")
                found[key].append(json.loads(done.stdout.splitlines()[-1]))
        data["results"] = {key: middle(rounds) for key, rounds in found.items()}
        data["raw"] = found
    with open(args.out + ".json", "w", encoding="utf8") as f:
        json.dump(data, f, indent=2)
    report(data, args.out + ".md")


if __name__ == "__main__":
    main()
