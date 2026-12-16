"""Một lần gọi a*x+y từ NumPy (16 triệu số): trước và sau khi dùng lại vùng nhớ kết quả + ghim lúc chép về.

    .venv-duel\\Scripts\\python experiments\\ram_to_card\\oneshot_after.py <dll cũ> <dll mới>

"cũ" = dll cũ và SYNBIT_RESULT_MB=0; "mới" = dll mới, mặc định. Mỗi cấu hình một tiến trình, xen kẽ 3 vòng.
"""
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def child():
    sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
    import numpy as np
    import duel_bench as duel

    x = np.random.default_rng(2026).random(duel.LONG, np.float32)
    y = x[::-1].copy()
    call = duel.SynBit("gpu").workload("saxpy", {"x": x, "y": y})["call"]

    def median(run):
        run()
        run()
        times = []
        for _ in range(15):
            start = time.perf_counter()
            run()
            times.append((time.perf_counter() - start) * 1e3)
        return statistics.median(times)

    held = []
    dropped = median(lambda: call())
    kept = median(lambda: held.append(call()))
    want = np.float32(2.5) * x + y
    wrong = int(np.count_nonzero(np.abs(np.asarray(held[-1]).view(np.float32) - want) > 1e-3 * np.abs(want)))
    print(f"{dropped:.2f} {kept:.2f} {wrong}")


def main():
    old, new = sys.argv[1], sys.argv[2]
    configs = {"cũ": {"SYNBIT_CORE_LIBRARY": old, "SYNBIT_RESULT_MB": "0"},
               "chỉ dùng lại": {"SYNBIT_CORE_LIBRARY": old},
               "chỉ ghim": {"SYNBIT_CORE_LIBRARY": new, "SYNBIT_RESULT_MB": "0"},
               "mới": {"SYNBIT_CORE_LIBRARY": new}}
    times = {name: [] for name in configs}
    for round_ in range(3):
        for name in list(configs)[:: 1 if round_ % 2 == 0 else -1]:
            out = subprocess.run([sys.executable, "-X", "utf8", os.path.abspath(__file__), "--child"],
                                 env={**os.environ, **configs[name]}, capture_output=True, text=True, check=True)
            times[name].append([float(v) for v in out.stdout.split()])
    for name, rows in times.items():
        dropped, kept, wrong = (statistics.median(column) for column in zip(*rows))
        print(f"{name:13s} bỏ kết quả sau mỗi lần: {dropped:6.2f} ms | giữ lại mọi kết quả: {kept:6.2f} ms | ô sai: {wrong:.0f}")


if __name__ == "__main__":
    child() if "--child" in sys.argv else main()
