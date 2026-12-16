"""Đo thử: quét một chuỗi dài bằng máy trạng thái hữu hạn (DFA), tuần tự và chia khúc rồi ghép.

Mỗi ký tự là một hàm trạng thái -> trạng thái (một ma trận 0/1 cỡ S x S); ghép hàm có tính kết hợp
nên chuỗi cắt được thành khúc. Mỗi khúc tính kết quả cho mọi trạng thái đầu (S lần việc), rồi ghép.
Chạy: .venv-duel\\Scripts\\python experiments\\loop_to_matrix\\dfa_scan.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
from synbit import rust_core
from synbit.backends import Runner
from synbit.cuda import Gpu
from matmul_gap_bench import timed

SEED = 2026
ALPHABET = 4
LENGTHS = (1 << 16, 1 << 20, 1 << 22)
STATES = (4, 16)
CHUNKS = (256, 4096, 65536)

SEQUENTIAL = """def f(t: index, text: u32s, table: u32s, n: i32) -> u32:
    state: u32 = 0
    for i in range(n):
        state = table[state * 4 + text[i]]
    return state
"""

CHUNK = """def f(t: index, text: u32s, table: u32s, n: i32, size: i32, states: i32) -> u32:
    chunk = t // states
    state = u32(t % states)
    for i in range(size):
        state = table[state * 4 + text[chunk * size + i]]
    return state
"""

JOIN = """def f(t: index, ends: u32s, states: i32, chunks: i32) -> u32:
    state: u32 = 0
    for c in range(chunks):
        state = ends[c * states + i32(state)]
    return state
"""


def launch(gpu, source, threads, scalars, arrays):
    program = rust_core.compile_source(source)
    runner = Runner(gpu, program)
    result = gpu.alloc(4 * threads).zero()
    bufs = list(arrays)

    def go():
        runner.reset_status()
        runner.launch(threads, result, scalars, bufs)
        runner.check()

    return go, result


def main():
    gpu = Gpu(0)
    rng = np.random.default_rng(SEED)
    for states in STATES:
        table = rng.integers(0, states, states * ALPHABET, dtype=np.uint32)
        d_table = gpu.alloc(table.nbytes).upload(table)
        for n in LENGTHS:
            text = rng.integers(0, ALPHABET, n, dtype=np.uint32)
            state = 0
            for c in text:
                state = table[state * ALPHABET + c]
            d_text = gpu.alloc(text.nbytes).upload(text)
            go, out = launch(gpu, SEQUENTIAL, 1, (n,), [(d_text, n), (d_table, table.size)])
            seq = timed(go)
            assert int(out.download(1)[0]) == state
            print(f"S={states} n={n}: tuần tự 1 luồng {seq:.2f} ms")
            for chunks in CHUNKS:
                size = n // chunks
                if size < 1 or n % chunks:
                    continue
                go1, ends = launch(gpu, CHUNK, chunks * states, (n, size, states), [(d_text, n), (d_table, table.size)])
                go2, last = launch(gpu, JOIN, 1, (states, chunks), [(ends, chunks * states)])
                ms1, ms2 = timed(go1), timed(go2)
                assert int(last.download(1)[0]) == state, "khác kết quả tuần tự"
                print(f"   {chunks:>6} khúc: tính {ms1:8.3f} + ghép {ms2:8.3f} = {ms1 + ms2:8.3f} ms  "
                      f"nhanh hơn {seq / (ms1 + ms2):7.2f} lần")


main()
