"""Speed and accuracy of the SynBit math library (sqrt exp log sin cos tan pow) against NumPy float32.

Run: .venv\\Scripts\\python bench\\math_bench.py [--quick]
Writes results/math_speed.md and results/math_speed.json.

The library is written in SynBit itself (synbit/mathlib.py) so every backend gives the same bits;
the price is that it does not use the hardware's own sqrt/exp/sin units. This script measures that price.

Columns (ms, fastest of REPEATS after one warm-up):
  numpy      np.<fn> on float32 arrays, one CPU thread
  rust-cpu   rust_core.run(backend="cpu") whole call (Rust reference interpreter, includes JSON copy)
  cuda res   Runner with data already on the GPU: BATCH launches queued, one sync, average per launch
  vk kernel  Vulkan, device-side kernel time reported by the driver (data not resident: whole call is far larger)
`plain` is the same kernel shape with one multiply-add (x * x + 1.0): the cost of everything except the function.
Every backend must give bit-identical results or the run stops. Inputs use a fixed seed. The GPU is shared with
other work on the machine and Vulkan kernel times in particular vary between runs: read them as an order of magnitude.
"""
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from synbit import rust_core  # noqa: E402
from synbit.backends import Runner  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

REPEATS = 5
SEED = 7
CPU_CAP = 1 << 16   # the Rust interpreter runs one thread at a time; time a smaller n and report ns per element
SIZES = (1 << 18, 1 << 22)
VULKAN_RUNS = 7
BATCH = 20         # launches queued back to back per timed sample; the figure is the average per launch


def make_inputs(rng, n):
    """Ranges where the library promises its documented accuracy."""
    return {
        "sqrt": rng.uniform(0, 1e6, n),
        "exp": rng.uniform(-80, 80, n),
        "log": rng.uniform(1e-6, 1e6, n),
        "sin": rng.uniform(-100, 100, n),
        "cos": rng.uniform(-100, 100, n),
        "tan": rng.uniform(-100, 100, n),
        "pow": rng.uniform(0.01, 50, n),
        "plain": rng.uniform(-10, 10, n),
    }


def numpy_reference(name, x, y):
    with np.errstate(all="ignore"):
        if name == "plain":
            return x * x + np.float32(1)
        if name == "pow":
            return np.power(x, y)
        return getattr(np, name)(x)


def source(name):
    if name == "plain":
        return "def k(t: index, x: f32s) -> f32:\n    return x[t] * x[t] + 1.0\n"
    if name == "pow":
        return "def k(t: index, x: f32s, y: f32s) -> f32:\n    return pow(x[t], y[t])\n"
    return f"def k(t: index, x: f32s) -> f32:\n    return {name}(x[t])\n"


def best_ms(fn, repeats=REPEATS):
    """Fastest of `repeats` runs after one warm-up. The machine is shared with other work, so a median
    is pulled up by whatever else ran at the moment; the fastest run is the closest to the cost itself."""
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return min(times)


def ulps(got, want):
    def ordered(v):
        i = np.asarray(v, np.float32).view(np.int32).astype(np.int64)
        return np.where(i < 0, -(i & 0x7FFFFFFF), i)
    both = np.isfinite(got) & np.isfinite(want)
    return int(np.abs(ordered(got[both]) - ordered(want[both])).max())


def run_one(name, n, rng, gpu, programs):
    x = make_inputs(rng, n)[name].astype(np.float32)
    y = rng.uniform(-3, 3, n).astype(np.float32)
    inputs = [x, y] if name == "pow" else [x]
    bits = [a.view(np.uint32) for a in inputs]
    program = programs[name]
    want = numpy_reference(name, x, y)

    def call(backend, count=n):
        return rust_core.run(program, count, arrays=[b[:count].copy() for b in bits], backend=backend).view(np.float32)

    row = {"function": name, "n": n, "instructions": len(program.code)}
    cpu_count = min(n, CPU_CAP)
    reference = call("cpu", cpu_count)
    row["rust_cpu_ms"] = best_ms(lambda: call("cpu", cpu_count), 3)
    row["rust_cpu_n"] = cpu_count
    row["numpy_ms"] = best_ms(lambda: numpy_reference(name, x, y))

    runner = Runner(gpu, program)
    bufs = [(gpu.alloc(b.nbytes).upload(b), len(b)) for b in bits]
    out = gpu.alloc(4 * n).zero()
    try:
        def resident():
            runner.reset_status()
            for _ in range(BATCH):
                runner.launch(n, out, [], bufs)
            runner.check()
        row["cuda_resident_ms"] = best_ms(resident) / BATCH
        cuda = out.download(n).view(np.float32)
    finally:
        for b, _ in bufs:
            b.free()
        out.free()
    if not np.array_equal(cuda[:cpu_count].view(np.uint32), reference.view(np.uint32)):
        raise SystemExit(f"{name}: CUDA differs from the CPU reference")

    kernel_ms = []

    def vulkan():
        _, ms = rust_core.run_timed(program, n, [], [b.copy() for b in bits], backend="vulkan")
        kernel_ms.append(ms)
    for _ in range(VULKAN_RUNS):
        vulkan()
    row["vulkan_kernel_ms"] = min(kernel_ms[1:]) if kernel_ms[-1] is not None else None
    vk = rust_core.run(program, n, arrays=[b.copy() for b in bits], backend="vulkan").view(np.float32)
    if not np.array_equal(vk.view(np.uint32), cuda.view(np.uint32)):
        raise SystemExit(f"{name}: Vulkan differs from CUDA")

    if name != "plain":
        row["max_ulp_vs_numpy"] = ulps(cuda, want)
        ok = np.isfinite(want) & (want != 0)
        row["max_rel_err_vs_numpy"] = float(np.max(np.abs(cuda[ok].astype(np.float64) / want[ok].astype(np.float64) - 1)))
    return row


def environment():
    def query(*cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return "unavailable"
    return {"python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform(),
            "cpu": platform.processor(), "seed": SEED, "repeats": REPEATS,
            "gpu": query("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader")}


def fmt(ms):
    return "-" if ms is None else (f"{ms:,.0f}" if ms >= 100 else f"{ms:.2f}")


def report(rows, env):
    lines = ["# Tốc độ thư viện hàm toán của SynBit", "",
             "Tạo bởi `bench/math_bench.py` (xem đầu file để biết cách chạy lại). Thời gian tính bằng ms, "
             f"lấy lần nhanh nhất trong {env['repeats']} lần sau 1 lần chạy nóng máy (máy dùng chung với việc khác nên trung vị bị kéo lên); số ngẫu nhiên cố định (seed {env['seed']}).", "",
             f"Môi trường: Python {env['python']}, NumPy {env['numpy']}, {env['platform']}, GPU {env['gpu']}.", "",
             "- `numpy`: hàm NumPy float32, một luồng CPU.",
             f"- `cuda res`: chạy trên GPU CUDA khi dữ liệu đã nằm sẵn trên GPU; xếp {BATCH} lần phóng liên tiếp rồi chờ một lần, lấy trung bình mỗi lần.",
             "- `vk kernel`: thời gian phần nhân do Vulkan báo (chỉ phía GPU).",
             f"- `rust-cpu`: bộ chạy tham chiếu bằng Rust trên CPU, đo ở n = {CPU_CAP:,} rồi đổi ra ns trên một phần tử.",
             "- `plain`: cùng hình dạng kernel nhưng chỉ một phép nhân cộng (x*x+1.0), tức chi phí mọi thứ trừ hàm.",
             "- `ulp`: sai số lớn nhất so với NumPy float32 (đơn vị ulp, chỉ tính giá trị hữu hạn); "
             "`sai số tương đối` tính trên cùng các giá trị.", ""]
    for n in sorted({r["n"] for r in rows}):
        lines += [f"## n = {n:,}", "",
                  "| hàm | số lệnh | numpy | cuda res | vk kernel | rust-cpu (ns/phần tử) | cuda res so với numpy | ulp lớn nhất | sai số tương đối |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["n"] != n:
                continue
            speed = r["numpy_ms"] / r["cuda_resident_ms"]
            ulp = r.get("max_ulp_vs_numpy")
            lines.append(f"| {r['function']} | {r['instructions']} | {fmt(r['numpy_ms'])} | {fmt(r['cuda_resident_ms'])} | "
                         f"{fmt(r['vulkan_kernel_ms'])} | {r['rust_cpu_ms'] * 1e6 / r['rust_cpu_n']:,.0f} | "
                         f"{speed:,.1f}x | {'-' if ulp is None else ulp} | "
                         f"{'-' if ulp is None else format(r['max_rel_err_vs_numpy'], '.1e')} |")
        lines.append("")
    lines += ["Ghi chú: kết quả của CPU, CUDA và Vulkan phải giống nhau từng bit, nếu khác thì script dừng. "
              "Ở `sin`, `cos`, `tan` sai số đo theo ulp bị phóng đại ở chỗ kết quả gần 0 (một ulp rất nhỏ), "
              "và `tan` có sai số lớn gần các điểm cực; độ chính xác tuyệt đối nằm trong `docs/FUNCTIONS.md`. "
              "`rust-cpu` gồm cả thời gian đổi mảng sang JSON nên chỉ để so cỡ độ lớn.", ""]
    return "\n".join(lines)


def main():
    quick = "--quick" in sys.argv
    env = environment()
    gpu = Gpu()
    names = ("plain", "sqrt", "exp", "log", "sin", "cos", "tan", "pow")
    programs = {name: rust_core.compile_source(source(name)) for name in names}
    rows = []
    for n in SIZES[:1] if quick else SIZES:
        rng = np.random.default_rng(SEED)
        for name in names:
            row = run_one(name, n, rng, gpu, programs)
            rows.append(row)
            print(json.dumps(row), flush=True)
    results = os.path.join(ROOT, "results")
    with open(os.path.join(results, "math_speed.json"), "w", encoding="utf-8") as f:
        json.dump({"environment": env, "rows": rows}, f, indent=1)
    with open(os.path.join(results, "math_speed.md"), "w", encoding="utf-8") as f:
        f.write(report(rows, env))


if __name__ == "__main__":
    main()
