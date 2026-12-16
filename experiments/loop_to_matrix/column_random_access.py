"""Đo thử: đọc ngẫu nhiên k dòng từ một cột N dòng trong tệp cột (synbit.columns).

So 4 cách: (A) CPU đọc qua mmap, (B) CPU đọc từng dòng bằng seek+read, (C) chép cả cột lên card rồi gom
bằng nhân GPU (tính cả chép), (D) cột đã nằm sẵn trên card, chỉ gom. Tệp nằm sẵn trong bộ đệm của hệ
điều hành (đã đọc một lần trước khi đo); chưa đo trường hợp tệp lạnh trên đĩa.
Chạy: .venv-duel\\Scripts\\python experiments\\loop_to_matrix\\column_random_access.py
"""
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from synbit import columns, rust_core
from synbit.backends import Runner
from synbit.cuda import Gpu
from synbit.fileio import FileReader

SEED = 2026
ROWS = (1 << 20, 1 << 24)
PICKS = (1, 100, 10_000, 1_000_000)
REPEATS = 7

GATHER = """def f(t: index, picks: u32s, column: u32s) -> u32:
    return column[picks[t]]
"""


def median_ms(fn):
    fn()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def main():
    gpu = Gpu(0)
    runner = Runner(gpu, rust_core.compile_source(GATHER))
    rng = np.random.default_rng(SEED)
    with tempfile.TemporaryDirectory() as folder, FileReader(gpu, direct=False) as reader:
        for rows in ROWS:
            values = rng.integers(0, 2**32, rows, dtype=np.uint32)
            path = os.path.join(folder, f"c{rows}.sbcl")
            columns.write(path, {"v": values})
            print(f"{rows} dòng ({rows * 4 / 1e6:.0f} MB)")
            with columns.Table.open(path) as table:
                table.column("v").sum()  # đưa tệp vào bộ đệm hệ điều hành
                offset = table._columns["v"][2]
                raw = open(path, "rb", buffering=0)
                resident = reader.load(path, offset, 4 * rows)[0]
                try:
                    for k in PICKS:
                        picks = rng.integers(0, rows, k, dtype=np.uint32)
                        want = values[picks]
                        a = median_ms(lambda: table.take("v", picks))
                        assert np.array_equal(table.take("v", picks)[0], want)
                        if k <= 10_000:
                            def per_row():
                                out = np.empty(k, np.uint32)
                                for j, i in enumerate(picks):
                                    raw.seek(offset + 4 * int(i))
                                    out[j] = int.from_bytes(raw.read(4), "little")
                                return out
                            b = median_ms(per_row)
                            assert np.array_equal(per_row(), want)
                        else:
                            b = None
                        d_picks = gpu.alloc(4 * k).upload(picks)
                        out = gpu.alloc(4 * k)

                        def gather(buffer):
                            runner.reset_status()
                            runner.launch(k, out, (), [(d_picks, k), (buffer, rows)])
                            runner.check()

                        def whole():
                            loaded = reader.load(path, offset, 4 * rows)[0]
                            d = gpu.alloc(4 * k).upload(picks)
                            runner.reset_status()
                            runner.launch(k, out, (), [(d, k), (loaded, rows)])
                            runner.check()
                            out.download(k)

                        c = median_ms(whole)
                        d = median_ms(lambda: gather(resident))
                        assert np.array_equal(out.download(k), want)
                        txt = "—" if b is None else f"{b:9.3f}"
                        print(f"  k={k:>9}: mmap {a:9.3f} | seek+read từng dòng {txt} | chép cả cột+gom {c:9.3f} "
                              f"| cột sẵn trên card, chỉ gom {d:7.3f} ms")
                finally:
                    raw.close()
                    del resident


main()
