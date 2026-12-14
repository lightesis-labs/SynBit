"""Measure SynBit programs against C++ and hand-written CUDA.

Run: .venv\\Scripts\\python bench\\run_bench.py [--rust]
(--rust adds the Rust direct PTX and Vulkan backends.)
Writes results/report.md, results/results.json and the saved programs (*.sbit).
"""
import ctypes as C
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT)

import kernels  # noqa: E402
from synbit import progfile  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.compiler import compile_kernel  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

REPEATS = 5
QUEENS, QUEENS_SPLIT, QUEENS_SOLUTIONS = 15, 4, 2279184
THREADS = os.cpu_count()
u32, i32, f32 = C.c_uint32, C.c_int32, C.c_float


def build_native(output_dir=OUT):
    dll = os.path.join(output_dir, "native.dll" if os.name == "nt" else "native.so")
    subprocess.run([sys.executable, "-m", "ziglang", "c++", "-shared", "-O3", "-march=native",
                    "-ffp-contract=off", "-o", dll, os.path.join(HERE, "native.cpp")], check=True)
    lib = C.CDLL(dll)
    lib.scan.restype = C.c_int64
    lib.nqueens.restype = C.c_int64
    return lib


def ptr(a):
    return a.ctypes.data_as(C.c_void_p)


def measure(fn, reset=None, repeats=REPEATS):
    """Median wall time in ms after one warm-up. `fn` must return when work is done."""
    times = []
    for i in range(repeats + 1):
        if reset:
            reset()
        start = time.perf_counter()
        fn()
        if i:
            times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


class Bench:
    def __init__(self, modes=("native", "interp"), output_dir=OUT, compiler=compile_kernel, codec=progfile,
                 vulkan=None):
        """`vulkan` is the rust_core module when the Vulkan backend is measured too."""
        self.modes, self.out, self.codec, self.vulkan = modes, output_dir, codec, vulkan
        os.makedirs(self.out, exist_ok=True)
        self.lib = build_native(self.out)
        self.gpu = Gpu()
        source = open(os.path.join(HERE, "handwritten.cu"), encoding="utf8").read()
        self.hand = {n: self.gpu.compile(source, n) for n in ["mandel", "scan", "lookup", "nqueens"] + kernels.SORT_KERNELS}
        self.programs, self.saved, self.runners, self.compile_ms = {}, {}, {}, {}
        for fn in kernels.ALL:
            name = fn.__name__
            path = os.path.join(self.out, f"{name}.sbit")
            with open(path, "wb") as f:
                f.write(codec.encode(compiler(fn)))
            with open(path, "rb") as f:
                saved = f.read()
            program = codec.decode(saved)   # run what is on disk
            self.programs[name] = program
            self.saved[name] = {"instructions": len(program.code), "bytes": len(saved)}
            for mode in self.modes:
                start = time.perf_counter()
                self.runners[name, mode] = Runner(self.gpu, program, mode)
                self.compile_ms.setdefault(mode, {})[name] = (time.perf_counter() - start) * 1000
        self.results = {}

    def gpu_cases(self, hand, run):
        labels = {"native": "GPU SynBit (translated)", "interp": "GPU SynBit (interpreted)",
                  "rust": "GPU SynBit (Rust direct PTX)"}
        return [("GPU hand-written", hand)] + [(labels[mode], run(mode)) for mode in self.modes]

    def record(self, workload, backend, ms, correct):
        self.results.setdefault(workload, {})[backend] = {"ms": round(ms, 3), "correct": bool(correct)}
        print(f"{workload:10s} {backend:26s} {ms:10.2f} ms  {'OK' if correct else 'WRONG'}", flush=True)
        if not correct:
            raise AssertionError(f"incorrect result: {workload}, {backend}")

    def buf(self, a):
        return self.gpu.alloc(a.nbytes).upload(a)

    def run_program(self, name, mode, threads, out, scalars, arrays, chunk=None):
        r = self.runners[name, mode]
        r.reset_status()
        r.launch(threads, out, scalars, arrays, chunk)
        r.check()

    def run_vulkan(self, names, steps, buffers):
        """Median kernel time of the same bitmap programs through Vulkan, data resident on the GPU."""
        programs = [self.programs[name] for name in names]
        timing = self.vulkan.vulkan_steps(programs, steps, buffers, repeats=REPEATS + 1)
        return statistics.median(timing["ms"][1:])

    # ---- workloads ------------------------------------------------------------
    def mandelbrot(self, side=2048, limit=1000):
        n = side * side
        args = (side, -2.0, -1.5, 3.0 / side, 3.0 / side, limit)
        cargs = (side, C.c_int64(n), f32(args[1]), f32(args[2]), f32(args[3]), f32(args[4]), limit)
        oracle = np.empty(n, np.int32)
        self.lib.mandel(ptr(oracle), *cargs, THREADS)
        got = np.empty(n, np.int32)
        for label, fn, threads in (("C++ 1 thread", self.lib.mandel, 1),
                                   (f"C++ {THREADS} threads", self.lib.mandel, THREADS),
                                   (f"C++ {THREADS} threads + AVX2", self.lib.mandel_avx2, THREADS)):
            ms = measure(lambda: fn(ptr(got), *cargs, threads), repeats=3 if threads == 1 else REPEATS)
            self.record("mandelbrot", label, ms, np.array_equal(got, oracle))
        out = self.gpu.alloc(4 * n)

        def hand():
            self.gpu.launch(self.hand["mandel"], n, [out, u32(n), i32(side)] + [f32(v) for v in args[1:5]] + [i32(limit)])
            self.gpu.sync()

        for label, fn in self.gpu_cases(hand, lambda mode: lambda: self.run_program(
                "mandelbrot", mode, n, out, args, [], 1 << 19 if mode == "interp" else None)):
            out.zero()
            ms = measure(fn)
            self.record("mandelbrot", label, ms, np.array_equal(out.download(n, np.int32), oracle))
        if self.vulkan:
            image = np.zeros(n, np.uint32)
            ms = self.run_vulkan(["mandelbrot"], [(0, n, args, [], 0)], [image])
            self.record("mandelbrot", "GPU SynBit (Vulkan)", ms, np.array_equal(image.view(np.int32), oracle))
        self.results["mandelbrot"]["_transfer_ms"] = round(measure(lambda: out.download(n)), 3)

    def scan(self, n=1 << 26, threads=1 << 16):
        rng = np.random.default_rng(1)
        data = rng.integers(0, 2**30, n, dtype=np.int32)
        target, where = -5, n - 12345           # near the end: almost a full scan
        data[where] = target
        found = [0]
        for label, t in (("C++ 1 thread", 1), (f"C++ {THREADS} threads", THREADS)):
            ms = measure(lambda: found.__setitem__(0, self.lib.scan(ptr(data), C.c_int64(n), i32(target), t)))
            self.record("scan", label, ms, found[0] == where)
        d, out = self.buf(data), self.gpu.alloc(4 * threads)

        def answer(run):
            run()
            hits = out.download(threads, np.int32)
            found[0] = hits[hits >= 0].min(initial=n)

        def hand():
            self.gpu.launch(self.hand["scan"], threads, [out, u32(threads), d, u32(n), i32(target)])

        for label, fn in self.gpu_cases(hand, lambda mode: lambda: self.run_program(
                "scan", mode, threads, out, (target, threads), [(d, n)])):
            out.zero()
            ms = measure(lambda: answer(fn))
            self.record("scan", label, ms, found[0] == where)
        if self.vulkan:
            hits = np.zeros(threads, np.uint32)
            ms = self.run_vulkan(["scan"], [(0, threads, (target, threads), [1], 0)], [hits, data.view(np.uint32)])
            signed = hits.view(np.int32)
            self.record("scan", "GPU SynBit (Vulkan)", ms, signed[signed >= 0].min(initial=n) == where)
        self.results["scan"]["_transfer_ms"] = round(measure(lambda: d.upload(data)), 3)
        d.free()
        out.free()

    def lookup(self, n=1 << 24, nq=1 << 22):
        rng = np.random.default_rng(2)
        data = np.sort(rng.integers(0, 2**30, n, dtype=np.int32))
        queries = rng.integers(0, 2**30, nq, dtype=np.int32)
        oracle = np.searchsorted(data, queries).astype(np.int32)
        got = np.empty(nq, np.int32)
        for label, t in (("C++ 1 thread", 1), (f"C++ {THREADS} threads", THREADS)):
            ms = measure(lambda: self.lib.lookup(ptr(data), C.c_int64(n), ptr(queries), ptr(got), C.c_int64(nq), t))
            self.record("lookup", label, ms, np.array_equal(got, oracle))
        d, q, out = self.buf(data), self.buf(queries), self.gpu.alloc(4 * nq)

        def hand():
            self.gpu.launch(self.hand["lookup"], nq, [out, u32(nq), d, u32(n), q])
            self.gpu.sync()

        for label, fn in self.gpu_cases(hand, lambda mode: lambda: self.run_program(
                "lookup", mode, nq, out, (), [(d, n), (q, nq)])):
            out.zero()
            ms = measure(fn)
            self.record("lookup", label, ms, np.array_equal(out.download(nq, np.int32), oracle))
        if self.vulkan:
            answers = np.zeros(nq, np.uint32)
            ms = self.run_vulkan(["lookup"], [(0, nq, (), [1, 2], 0)],
                                 [answers, data.view(np.uint32), queries.view(np.uint32)])
            self.record("lookup", "GPU SynBit (Vulkan)", ms, np.array_equal(answers.view(np.int32), oracle))

        def transfer():
            d.upload(data)
            q.upload(queries)
            out.download(nq)

        self.results["lookup"]["_transfer_ms"] = round(measure(transfer), 3)
        for b in (d, q, out):
            b.free()

    def sort(self, n=1 << 24):
        rng = np.random.default_rng(3)
        keys = rng.integers(0, 2**32, n, dtype=np.uint64).astype(np.uint32)
        oracle = np.sort(keys)
        work, tmp = keys.copy(), np.empty(n, np.uint32)

        def reset():
            work[:] = keys

        for label, fn in (("C++ std::sort 1 thread", lambda: self.lib.sort_std(ptr(work), C.c_int64(n))),
                          (f"C++ radix {THREADS} threads", lambda: self.lib.sort_radix(ptr(work), ptr(tmp), C.c_int64(n), THREADS))):
            ms = measure(fn, reset, repeats=3)
            self.record("sort", label, ms, np.array_equal(work, oracle))

        blocks = -(-n // kernels.SORT_BLOCK)
        sizes = (n, n, 16 * blocks, 16 * blocks // kernels.SUM_CHUNK + 1)
        bufs = [self.gpu.alloc(4 * s) for s in sizes]
        dummy = self.gpu.alloc(4 * max(blocks, sizes[3]))

        def upload():
            bufs[0].upload(keys)

        def hand_launch(name, threads, scalars, arrays):
            h = self.hand[name]
            a = [b for b, _ in arrays]
            ln = [u32(c) for _, c in arrays]
            args = {
                "histogram": lambda: [a[0], ln[0], a[1], u32(scalars[0]), u32(scalars[1])],
                "chunk_sum": lambda: [a[0], ln[0], a[1], u32(scalars[0])],
                "prefix": lambda: [a[0], ln[0]],
                "offsets": lambda: [a[0], ln[0], a[1], u32(scalars[0])],
                "scatter": lambda: [a[0], ln[0], a[1], a[2], u32(scalars[0]), u32(scalars[1])],
            }[name]()
            self.gpu.launch(h, threads, args + [u32(threads)])

        def ours(mode):
            def run():
                runners = {k: self.runners[k, mode] for k in kernels.SORT_KERNELS}
                for r in runners.values():
                    r.reset_status()
                kernels.radix_sort(lambda name, t, s, a: runners[name].launch(t, dummy, s, a), *bufs, n)
                for r in runners.values():
                    r.check()
            return run

        def hand():
            kernels.radix_sort(hand_launch, *bufs, n)
            self.gpu.sync()

        for label, fn in self.gpu_cases(hand, ours):
            ms = measure(fn, upload)
            self.record("sort", label, ms, np.array_equal(bufs[0].download(n), oracle))
        if self.vulkan:
            host = [keys.copy()] + [np.zeros(s, np.uint32) for s in sizes[1:]]
            host.append(np.zeros(max(blocks, sizes[3]), np.uint32))       # unused outputs
            steps = []
            kernels.radix_sort(lambda name, t, sc, a: steps.append(
                (kernels.SORT_KERNELS.index(name), t, sc, [b for b, _ in a], 4)), 0, 1, 2, 3, n)
            ms = self.run_vulkan(kernels.SORT_KERNELS, steps, host)
            self.record("sort", "GPU SynBit (Vulkan)", ms, np.array_equal(host[0], oracle))

        def transfer():
            bufs[0].upload(keys)
            bufs[0].download(n)

        self.results["sort"]["_transfer_ms"] = round(measure(transfer), 3)
        for b in bufs + [dummy]:
            b.free()

    def nqueens(self, size=QUEENS, split=QUEENS_SPLIT, expected=QUEENS_SOLUTIONS):
        threads = size ** split
        found = [0]
        for label, t in (("C++ 1 thread", 1), (f"C++ {THREADS} threads", THREADS)):
            ms = measure(lambda: found.__setitem__(0, self.lib.nqueens(size, t)), repeats=3)
            self.record("nqueens", label, ms, found[0] == expected)
        out = self.gpu.alloc(4 * threads)

        def hand():
            self.gpu.launch(self.hand["nqueens"], threads, [out, u32(threads), i32(size), i32(split)])
            self.gpu.sync()

        for label, fn in self.gpu_cases(hand, lambda mode: lambda: self.run_program(
                "nqueens", mode, threads, out, (size, split), [], 1 << 13 if mode == "interp" else None)):
            out.zero()
            ms = measure(fn)
            self.record("nqueens", label, ms, int(out.download(threads).sum()) == expected)
        if self.vulkan:
            counts = np.zeros(threads, np.uint32)
            ms = self.run_vulkan(["nqueens"], [(0, threads, (size, split), [], 0)], [counts])
            self.record("nqueens", "GPU SynBit (Vulkan)", ms, int(counts.sum()) == expected)
        self.results["nqueens"]["_transfer_ms"] = round(measure(lambda: out.download(threads)), 3)
        out.free()

    # ---- report ------------------------------------------------------------------
    def report(self):
        smi = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        data = {"gpu": self.gpu.name, "gpu_info": smi, "cpu": platform.processor(), "threads": THREADS,
                "repeats": REPEATS, "results": self.results, "programs": self.saved,
                "compile_ms": self.compile_ms}
        with open(os.path.join(self.out, "results.json"), "w", encoding="utf8") as f:
            json.dump(data, f, indent=2)
        titles = {"mandelbrot": "Mandelbrot 2048x2048, 1000 iterations", "scan": "Find one value among 67 million",
                  "lookup": "4 million lookups in 16 million sorted values", "sort": "Sort 16 million numbers",
                  "nqueens": f"Count all ways to place {QUEENS} queens (backtracking search)"}
        lines = ["# SynBit - measured results", "",
                 f"GPU: {self.gpu.name} ({smi}). CPU: {THREADS} threads. Median of repeated runs.", ""]
        columns = ["GPU hand-written", "GPU SynBit (Rust direct PTX)", "GPU SynBit (Vulkan)"]
        columns = [c for c in columns if all(c in rows for rows in self.results.values())]
        lines += ["## Summary (ms, lower is better)", "",
                  "| Task | Best C++ | " + " | ".join(columns) + " |",
                  "|---|---:|" + "---:|" * len(columns)]
        for key, rows in self.results.items():
            best = min(v["ms"] for k, v in rows.items() if k.startswith("C++"))
            cells = [f"{rows[c]['ms']:.2f} ({best / rows[c]['ms']:.1f}x)" for c in columns]
            lines.append(f"| {titles[key]} | {best:.2f} | " + " | ".join(cells) + " |")
        lines += ["", "In brackets: how many times faster than the best C++.", ""]
        for key, rows in self.results.items():
            hand = rows["GPU hand-written"]["ms"]
            best = min(v["ms"] for k, v in rows.items() if k.startswith("C++"))
            lines += [f"## {titles[key]}", "", "| Way of running | Time (ms) | vs best C++ | vs hand-written GPU | Correct |",
                      "|---|---:|---:|---:|---|"]
            for label, v in rows.items():
                if not label.startswith("_"):
                    lines.append(f"| {label} | {v['ms']:.2f} | {best / v['ms']:.1f}x | {hand / v['ms']:.2f}x | "
                                 f"{'yes' if v['correct'] else 'NO'} |")
            lines += ["", f"Moving the data between PC and graphics card: {rows['_transfer_ms']:.1f} ms "
                          "(not included above).", ""]
        lines += ["Speed columns: above 1x = faster than the reference."]
        lines += ["", "## Compilation", "", "Times include translation and driver loading; driver JIT caches may be warm.", ""]
        for mode, times in self.compile_ms.items():
            lines.append(f"- {mode}: {sum(times.values()) / len(times):.3f} ms per program (mean).")
        if self.vulkan:
            lines += ["", "Vulkan times are wall time from submitting the prerecorded kernels until the GPU signals",
                      "completion; CUDA times are launch plus synchronization. Both use data already on the GPU."]
        lines += ["", "Execution times use resident GPU buffers, include launch and synchronization, and exclude",
                  "source parsing, program decoding, compilation and bulk data transfer. Rust PTX generation",
                  "runs in Rust; this benchmark reuses the Python CUDA driver to keep the launch path comparable.",
                  "The standalone Rust CUDA driver is checked separately by differential tests; JSON transfer",
                  "and per-call context creation make that convenience interface unsuitable for throughput timing.",
                  "", "## Programs", "",
                  "| Program | Instructions | Bytes |", "|---|---:|---:|"]
        lines += [f"| {n} | {b['instructions']} | {b['bytes']} |" for n, b in self.saved.items()]
        with open(os.path.join(self.out, "report.md"), "w", encoding="utf8") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--rust", action="store_true", help="Include Rust direct PTX; write a separate results/rust report")
    args = parser.parse_args()
    if args.rust:
        from synbit import rust_core
        bench = Bench(modes=("native", "interp", "rust"), output_dir=os.path.join(OUT, "rust"),
                      compiler=rust_core.compile_kernel, codec=rust_core, vulkan=rust_core)
    else:
        bench = Bench()
    bench.mandelbrot()
    bench.scan()
    bench.lookup()
    bench.sort()
    bench.nqueens()
    bench.report()
