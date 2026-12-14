"""Đo vùng nhớ dùng chung của SynBit và đối chiếu từng bit với cách tính từng ô.

Matrix product, f32, square, row-major. Compares on the same GPU:
  - synbit      : SynBit CUDA kernel, one thread per output value (bounds checks + loop budget)
  - shared      : SynBit, 16x16 tiles, same checks and order of addition
  - naive       : CUDA C++ with the same loop, no checks, no fused multiply-add
  - tiled       : CUDA C++, 16x16 tiles staged in shared memory, same k order, no fused multiply-add
  - tiled_fma   : the tiled kernel with fused multiply-add (results may differ)

    .venv-duel\\Scripts\\python bench\\matmul_gap_bench.py
"""
import ctypes as C
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from synbit import rust_core  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.cuda import Gpu, _load_nvrtc  # noqa: E402

SEED, REPEATS, ROUNDS, TILE = 2026, 15, 3, 16

SYNBIT = """def matmul(t: index, a: f32s, b: f32s, n: i32) -> f32:
    i = t // n
    j = t % n
    s = 0.0
    k = 0
    while k < n:
        s += a[i * n + k] * b[k * n + j]
        k += 1
    return s
"""

SHARED = """def matmul(t: index, a: f32s, b: f32s, c: f32s, n: i32) -> None:
    left: f32s = shared(256)
    right: f32s = shared(256)
    tiles = n // 16
    group = t // 256
    lane = t % 256
    tx = lane % 16
    ty = lane // 16
    row = group // tiles * 16 + ty
    col = group % tiles * 16 + tx
    s = 0.0
    k0 = 0
    while k0 < n:
        left[lane] = a[row * n + k0 + tx]
        right[lane] = b[(k0 + ty) * n + col]
        barrier()
""" + "".join(f"        s += left[ty * 16 + {k}] * right[{k * TILE} + tx]\n"
              for k in range(TILE)) + """        barrier()
        k0 += 16
    c[row * n + col] = s
"""

CUDA = r"""
#define T 16
extern "C" __global__ void naive(float *c, const float *a, const float *b, int n) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n * n) return;
  int i = t / n, j = t % n;
  float s = 0.0f;
  for (int k = 0; k < n; k++) s += a[i * n + k] * b[k * n + j];
  c[t] = s;
}
// 256 threads per block = one 16x16 tile of c; n must be a multiple of 16.
extern "C" __global__ void tiled(float *c, const float *a, const float *b, int n) {
  __shared__ float as[T][T], bs[T][T];
  int tiles = n / T, tile = blockIdx.x;
  int ty = threadIdx.x / T, tx = threadIdx.x % T;
  int i = (tile / tiles) * T + ty, j = (tile % tiles) * T + tx;
  float s = 0.0f;
  for (int k0 = 0; k0 < n; k0 += T) {
    as[ty][tx] = a[i * n + k0 + tx];
    bs[ty][tx] = b[(k0 + ty) * n + j];
    __syncthreads();
    for (int k = 0; k < T; k++) s += as[ty][k] * bs[k][tx];
    __syncthreads();
  }
  c[i * n + j] = s;
}
"""


def compile_cuda(gpu, entry, fma):
    """Like Gpu.compile, but lets fused multiply-add be switched on."""
    rtc = gpu.rtc = gpu.rtc or _load_nvrtc()
    prog = C.c_void_p()
    rtc.nvrtcCreateProgram(C.byref(prog), CUDA.encode(), b"k.cu", 0, None, None)
    opts = [f"--gpu-architecture={gpu.arch}".encode(), b"--fmad=true" if fma else b"--fmad=false"]
    if rtc.nvrtcCompileProgram(prog, len(opts), (C.c_char_p * len(opts))(*opts)):
        raise RuntimeError("nvrtc failed")
    size = C.c_size_t()
    rtc.nvrtcGetPTXSize(prog, C.byref(size))
    ptx = C.create_string_buffer(size.value)
    rtc.nvrtcGetPTX(prog, ptx)
    rtc.nvrtcDestroyProgram(C.byref(prog))
    return gpu.load_ptx(ptx.value, entry)


def timed(fn):
    fn()  # warm up
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def run(gpu, n):
    if n <= 0 or n % TILE:
        raise ValueError("Cạnh phải là bội dương của 16")
    rng = np.random.default_rng(SEED)
    a, b = rng.random(n * n, dtype=np.float32), rng.random(n * n, dtype=np.float32)
    da, db = gpu.alloc(a.nbytes).upload(a.view(np.uint32)), gpu.alloc(b.nbytes).upload(b.view(np.uint32))
    out = gpu.alloc(4 * n * n).zero()
    runner = Runner(gpu, rust_core.compile_source(SYNBIT))
    tiled = Runner(gpu, rust_core.compile_source(SHARED))
    scratch = gpu.alloc(4 * n * n)
    kernels = {"naive": compile_cuda(gpu, "naive", False), "tiled": compile_cuda(gpu, "tiled", False),
               "tiled_fma": compile_cuda(gpu, "tiled", True)}

    def synbit():
        runner.reset_status()
        runner.launch(n * n, out, (n,), [(da, a.size), (db, b.size)])
        runner.check()

    def shared():
        tiled.reset_status()
        tiled.launch(n * n, scratch, (n,), [(da, a.size), (db, b.size), (out, n * n)])
        tiled.check()

    def cuda(name):
        def go():
            gpu.launch(kernels[name], n * n, [out, da, db, C.c_int32(n)], block=TILE * TILE)
            gpu.sync()
        return go

    jobs = {"synbit": synbit, "shared": shared, **{name: cuda(name) for name in kernels}}
    times = {name: [] for name in jobs}
    values = {}
    for round_ in range(ROUNDS):
        order = list(jobs) if round_ % 2 == 0 else list(reversed(jobs))
        for name in order:
            out.zero()
            gpu.sync()
            times[name].append(timed(jobs[name]))
            values[name] = out.download(n * n).copy()
        for name in ("shared", "naive", "tiled"):
            np.testing.assert_array_equal(values[name], values["synbit"], err_msg=name)
    runner.close()
    tiled.close()
    for buf in (da, db, out, scratch):
        buf.free()
    flop = 2.0 * n ** 3
    row = {}
    for name in jobs:
        ms = float(np.median(times[name]))
        row[name] = {"ms": ms, "round_ms": times[name], "tflops": flop / ms / 1e9,
                     "differ_from_synbit": int(np.count_nonzero(values[name] != values["synbit"]))}
    return row


def main():
    gpu = Gpu(0)
    report = {"device": gpu.name, "python": platform.python_version(), "os": platform.platform(), "numpy": np.__version__,
              "seed": SEED, "repeats": REPEATS, "rounds": ROUNDS, "rows": {}}
    for n in (1024, 2048):
        row = report["rows"][n] = run(gpu, n)
        for name, r in row.items():
            print(f"n={n} {name:10s} {r['ms']:8.3f} ms {r['tflops']:6.2f} TFLOP/s "
                  f"differ={r['differ_from_synbit']}/{n * n}")
    if "--stdout" in sys.argv:
        print(json.dumps(report, indent=2))
        return
    path = os.path.join(ROOT, "results", "matmul_gap.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(path)


if __name__ == "__main__":
    main()
