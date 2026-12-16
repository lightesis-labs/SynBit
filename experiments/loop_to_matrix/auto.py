"""Vòng lặp thường so với vòng lặp được trình biên dịch tự nhảy bằng ma trận (CUDA và CPU).

Cùng một mã nguồn; bản thường lấy từ trình biên dịch Python với phần nhảy tắt đi.
Chạy: .venv-duel\\Scripts\\python experiments\\loop_to_matrix\\auto.py
"""
import ast
import os
import sys
import textwrap

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
from synbit import compiler, rust_core
from synbit.backends import Runner
from synbit.cuda import Gpu
from synbit.desugar import prepare
from matmul_gap_bench import timed

SEED = 2026
THREADS = {"gpu": 1 << 20, "cpu": 1 << 12}
# trips, chosen around the thresholds MIN_TRIPS and TRIPS_PER_CELL * n^2
STEPS = (33, 65, 257, 1025, 16384)

KERNELS = {
    "1 giá trị": """def f(t: index, x: u32s, m: i32) -> u32:
    v = x[t]
    for k in range(m):
        v = v * 1664525 + 1013904223
    return v
""",
    "2 giá trị": """def f(t: index, x: u32s, m: i32) -> u32:
    prev = x[t]
    cur = u32(t)
    for k in range(m):
        step = prev + cur
        prev = cur
        cur = step
    return cur
""",
    "4 giá trị": """def f(t: index, x: u32s, m: i32) -> u32:
    a = x[t]
    b: u32 = 2
    c: u32 = 3
    d: u32 = 4
    for k in range(m):
        a, b, c, d = b + c * 3, c - d, d + a, a * 5 + 1
    return a ^ b ^ c ^ d
""",
}


def plain(source):
    fn = prepare(ast.parse(textwrap.dedent(source)))
    return compiler._Compiler(fn).build(fn, 1 << 24, jump_linear_loops=False)


def measure(gpu, program, backend, x, m):
    n = x.size
    if backend == "cpu":
        out = []
        ms = timed(lambda: out.append(rust_core.run(program, n, (m,), [x], backend="cpu")))
        return ms, out[-1]
    runner = Runner(gpu, program)
    data = gpu.alloc(x.nbytes).upload(x)
    result = gpu.alloc(4 * n).zero()

    def launch():
        runner.reset_status()
        runner.launch(n, result, (m,), [(data, n)])
        runner.check()

    ms = timed(launch)
    return ms, result.download(n)


def main():
    gpu = Gpu(0)
    rng = np.random.default_rng(SEED)
    for backend, threads in THREADS.items():
        x = rng.integers(0, 2**32, threads, dtype=np.uint32)
        print(f"{backend}, {threads} luồng")
        for name, source in KERNELS.items():
            loop, jumped = plain(source), rust_core.compile_source(source)
            for m in STEPS:
                before, expected = measure(gpu, loop, backend, x, m)
                after, got = measure(gpu, jumped, backend, x, m)
                if not np.array_equal(expected, got):
                    raise AssertionError(f"{name} m={m}: khác vòng lặp thường")
                print(f"  {name}  m={m:>6}  lặp {before:9.3f} ms  tự đổi {after:9.3f} ms  tỉ lệ {before / after:8.2f}")


main()
