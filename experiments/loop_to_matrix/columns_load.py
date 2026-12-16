"""Đo thử: tệp cột (synbit.columns) — mở, kiểm tra tổng kiểm, đưa lên card, đọc bằng CPU.

Cùng bảng 3 cột (i32, u32, f32; hạt giống 2026) như format_load.py, tệp nằm sẵn trong bộ đệm hệ điều hành.
Chạy: .venv-duel\\Scripts\\python experiments\\loop_to_matrix\\columns_load.py
"""
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from synbit import columns
from synbit.cuda import Gpu
from synbit.fileio import FileReader

ROWS = (1 << 16, 1 << 20, 1 << 24)
REPEATS = 7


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
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as folder, FileReader(gpu, direct=False) as reader:
        for rows in ROWS:
            data = {"a": rng.integers(-2**31, 2**31, rows, dtype=np.int32),
                    "b": rng.integers(0, 2**32, rows, dtype=np.uint32),
                    "c": rng.random(rows, dtype=np.float32)}
            path = os.path.join(folder, f"t{rows}.sbcl")
            start = time.perf_counter()
            size = columns.write(path, data)
            write_ms = (time.perf_counter() - start) * 1000
            print(f"{rows} dòng, tệp {size / 1e6:.1f} MB (ghi {write_ms:.1f} ms)")

            def open_close():
                columns.Table.open(path).close()

            def verify():
                with columns.Table.open(path) as table:
                    table.verify()

            def cpu_sum():
                with columns.Table.open(path) as table:
                    return [float(table.column(n).astype(np.float64).sum()) for n in "abc"]

            def to_card():
                with columns.Table.open(path) as table:
                    return table.to_gpu(reader)

            print(f"  mở + đóng (chỉ đọc tiêu đề)  {median_ms(open_close):9.3f} ms")
            print(f"  kiểm tra tổng kiểm cả tệp    {median_ms(verify):9.3f} ms")
            print(f"  CPU: mở + cộng 3 cột         {median_ms(cpu_sum):9.3f} ms")
            print(f"  card: mở + đưa 3 cột lên     {median_ms(to_card):9.3f} ms")
            with columns.Table.open(path) as table:
                for name, buffer in table.to_gpu(reader).items():
                    got = buffer.download(rows)
                    assert np.array_equal(got, data[name].view(np.uint32)), name


main()
