"""Do toc do bo mo phong luong tu synbit/quantum.py tren GPU (CUDA va Vulkan).

Chay: .venv\\Scripts\\python bench\\quantum_sim_bench.py
Mach thu: H len moi qubit, roi CNOT noi tiep (q -> q+1): moi lop n + (n-1) cong.
Den CHECK_UP_TO qubit, trang thai cuoi phai trung tung bit voi ban NumPy doc lap.
"""
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from synbit.quantum import H, X, StateVector  # noqa: E402

QUBITS = (16, 20, 24, 27)
BACKENDS = ("gpu", "vulkan")
CHECK_UP_TO = 20       # ban NumPy dung chi so ngau nhien, lon hon thi qua cham
WARMUP_SECONDS = 1.0   # card ha xung khi ranh; chua lam nong thi so do sai toi ~20 lan
REPEATS = 7
SHOTS = 1000


def layer(s):
    for q in range(s.qubits):
        s.apply(H, q)
    for q in range(s.qubits - 1):
        s.apply(X, q + 1, controls=[q])
    return 2 * s.qubits - 1


def median_ms(fn):
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def case(n, backend):
    row = {"qubits": n, "backend": backend, "state_mb": 8 * (1 << n) / 2 ** 20}
    with StateVector(n, backend) as s:
        gates = layer(s)
        if n <= CHECK_UP_TO:
            with StateVector(n, "numpy") as ref:
                layer(ref)
                row["matches_numpy_bits"] = bool(np.array_equal(
                    s.amplitudes().view(np.uint32), ref.amplitudes().view(np.uint32)))
            if not row["matches_numpy_bits"]:
                raise SystemExit(f"{backend} {n} qubit: khac NumPy")

        def run_layer():
            layer(s)
            s.finish()
        warm_until = time.perf_counter() + WARMUP_SECONDS
        while time.perf_counter() < warm_until:
            run_layer()
        row["ms_per_gate"] = median_ms(run_layer) / gates
        row["probability_one_ms"] = median_ms(lambda: s.probability_one(n // 2))
        rng = np.random.default_rng(0)
        row["sample_1000_ms"] = median_ms(lambda: s.sample(SHOTS, rng))
    return row


def main():
    rows = []
    for n in QUBITS:
        for backend in BACKENDS:
            rows.append(case(n, backend))
            print(json.dumps(rows[-1]), flush=True)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                          "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
    with open(os.path.join(ROOT, "results", "quantum_sim.json"), "w", encoding="utf-8") as f:
        json.dump({"gpu": smi, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
