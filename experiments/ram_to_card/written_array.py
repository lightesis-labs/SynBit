"""Kernel ghi vào mảng của người gọi (ra[i] = x[i] + 1, 16 triệu số): ghim lúc chép về có làm chậm không,
khi mảng ghi là mảng np.zeros mới tinh (chưa ai chạm) và khi là mảng dùng lại.

    .venv\\Scripts\\python experiments\\ram_to_card\\written_array.py <dll cũ> <dll mới>

Mỗi cấu hình một tiến trình, xen kẽ 3 vòng.
"""
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
N = 1 << 24


def child():
    sys.path[:0] = [ROOT]
    import numpy as np
    from synbit import rust_core

    program = rust_core.compile_source("def f(i: index, x: u32s, ra: u32s) -> None:\n    ra[i] = x[i] + 1\n")
    x = np.arange(N, dtype=np.uint32)
    held = []

    def median(run):
        run()
        run()
        times = []
        for _ in range(15):
            start = time.perf_counter()
            run()
            times.append((time.perf_counter() - start) * 1e3)
        return statistics.median(times)

    def fresh():
        ra = np.zeros(N, np.uint32)
        rust_core.run(program, N, arrays=(x, ra))
        held.append(ra)

    kept_ra = np.zeros(N, np.uint32)
    new = median(fresh)
    again = median(lambda: rust_core.run(program, N, arrays=(x, kept_ra)))
    wrong = int(np.count_nonzero(held[-1] != x + 1)) + int(np.count_nonzero(kept_ra != x + 1))
    print(f"{new:.2f} {again:.2f} {wrong}")


def main():
    configs = {"cũ": sys.argv[1], "mới": sys.argv[2]}
    times = {name: [] for name in configs}
    for round_ in range(3):
        for name in list(configs)[:: 1 if round_ % 2 == 0 else -1]:
            out = subprocess.run([sys.executable, "-X", "utf8", os.path.abspath(__file__), "--child"],
                                 env={**os.environ, "SYNBIT_CORE_LIBRARY": configs[name]},
                                 capture_output=True, text=True, check=True)
            times[name].append([float(v) for v in out.stdout.split()])
    for name, rows in times.items():
        new, again, wrong = (statistics.median(column) for column in zip(*rows))
        print(f"{name:4s} mảng ghi mới tinh: {new:6.2f} ms | mảng ghi dùng lại: {again:6.2f} ms | ô sai: {wrong:.0f}")


if __name__ == "__main__":
    child() if "--child" in sys.argv else main()
