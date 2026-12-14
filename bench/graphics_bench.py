"""Can SynBit draw a 3D scene from formulas and run a physics simulation?

Two kernels, each compared with the same algorithm written directly in CUDA C++:
  render  ray marching over signed distance functions (no 3D model, no triangles)
  wave    2D wave equation, one launch per time step

SynBit has no sqrt, so its render kernel uses Newton iterations. The CUDA C++
version is measured both that way and with the hardware sqrtf.

Run: .venv/Scripts/python.exe -m bench.graphics_bench
Writes results/graphics.md, results/graphics.json and results/graphics_sdf.png.
"""
import ctypes as C
import json
import pathlib
import statistics
import struct
import time
import zlib

import numpy as np

import synbit
from synbit import cpu_ref, rust_core
from synbit.backends import Runner
from synbit.cuda import Gpu

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"
REPEATS = 15
SPHERES = (("a", -0.8, 0.0, 0.0, 0.9), ("b", 0.55, 0.25, -0.2, 0.7), ("c", 0.1, -0.55, -0.7, 0.45))
BLEND = 0.5
NEWTON_STEPS = 8
MARCH_STEPS = 96


def synbit_sqrt(out, value, indent):
    pad = " " * indent
    return (f"{pad}{out} = ({value} + 1.0) * 0.5\n"
            f"{pad}for k in range({NEWTON_STEPS}):\n"
            f"{pad}    {out} = 0.5 * ({out} + {value} / {out})\n")


def render_source():
    """The scene is data (x, y, z, radius per sphere), so one kernel draws any number of them."""
    return ("def render(i: index, width: i32, height: i32, scene: f32s) -> u32:\n"
            "    u = (f32(i % width) - f32(width) * 0.5) / f32(height)\n"
            "    v = (f32(height) * 0.5 - f32(i // width)) / f32(height)\n"
            "    q = u * u + v * v + 1.0\n"
            + synbit_sqrt("length", "q", 4)
            + "    rx = u / length\n    ry = v / length\n    rz = 1.0 / length\n"
            "    t = 0.0\n    hit = 0\n"
            f"    for step in range({MARCH_STEPS}):\n"
            "        px = rx * t\n        py = ry * t\n        pz = rz * t - 3.0\n"
            "        body = 1000.0\n        best = 1000.0\n"
            "        for j in range(0, len(scene), 4):\n"
            "            dx = px - scene[j]\n            dy = py - scene[j + 1]\n"
            "            dz = pz - scene[j + 2]\n"
            "            q = dx * dx + dy * dy + dz * dz\n"
            + synbit_sqrt("s", "q", 12)
            + "            s = s - scene[j + 3]\n"
            "            if s < best:\n                best = s\n"
            "                nx = dx\n                ny = dy\n                nz = dz\n"
            "            h = s - body\n"
            "            if h < 0.0:\n                h = -h\n"
            f"            h = max({BLEND} - h, 0.0) / {BLEND}\n"
            f"            body = min(body, s) - h * h * {BLEND * 0.25}\n"
            "        ground = py + 1.0\n"
            "        d = min(body, ground)\n"
            "        if d < 0.002:\n            hit = 1\n            break\n"
            "        t = t + d\n"
            "        if t > 12.0:\n            break\n"
            "    if hit == 0:\n        return 20\n"
            "    if ground < body:\n        nx = 0.0\n        ny = 1.0\n        nz = 0.0\n"
            "    q = nx * nx + ny * ny + nz * nz\n"
            + synbit_sqrt("length", "q", 4)
            + "    light = (nz * -0.55 + ny * 0.7 - nx * 0.45) / length\n"
            "    light = max(light, 0.0)\n"
            "    return u32(40.0 + 215.0 * light)\n")


def render_cuda(use_sqrtf):
    root = "sqrtf(q)" if use_sqrtf else "newton(q)"
    return f"""
__device__ float newton(float q) {{
  float s = (q + 1.0f) * 0.5f;
  for (int k = 0; k < {NEWTON_STEPS}; ++k) s = 0.5f * (s + q / s);
  return s;
}}
extern "C" __global__ void render(unsigned int* out, int width, int height,
                                  const float* scene, int scene_length) {{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width * height) return;
  float u = ((float)(i % width) - (float)width * 0.5f) / (float)height;
  float v = ((float)height * 0.5f - (float)(i / width)) / (float)height;
  float q = u*u + v*v + 1.0f;
  float len = {root};
  float rx = u / len, ry = v / len, rz = 1.0f / len;
  float t = 0, px, py, pz, body = 0, ground = 0, nx = 0, ny = 0, nz = 0;
  int hit = 0;
  for (int step = 0; step < {MARCH_STEPS}; ++step) {{
    px = rx * t; py = ry * t; pz = rz * t - 3.0f;
      body = 1000.0f;
      float best = 1000.0f;
      for (int j = 0; j < scene_length; j += 4) {{
        float dx = px - scene[j], dy = py - scene[j + 1], dz = pz - scene[j + 2];
        float q = dx*dx + dy*dy + dz*dz;
        float s = {root} - scene[j + 3];
        if (s < best) {{ best = s; nx = dx; ny = dy; nz = dz; }}
        float h = fabsf(s - body);
        h = fmaxf({BLEND}f - h, 0.0f) / {BLEND}f;
        body = fminf(body, s) - h*h*{BLEND * 0.25}f;
      }}
      ground = py + 1.0f;
      float d = fminf(body, ground);
      if (d < 0.002f) {{ hit = 1; break; }}
      t += d;
      if (t > 12.0f) break;
  }}
  if (!hit) {{ out[i] = 20; return; }}
  if (ground < body) {{ nx = 0; ny = 1; nz = 0; }}
  q = nx*nx + ny*ny + nz*nz;
  float light = (nz * -0.55f + ny * 0.7f - nx * 0.45f) / {root};
  out[i] = (unsigned int)(40.0f + 215.0f * fmaxf(light, 0.0f));
}}
"""


WAVE = """
def wave(i: index, width: i32, c: f32, previous: f32s, current: f32s, result: f32s) -> None:
    x = i % width
    y = i // width
    if x == 0 or y == 0 or x == width - 1 or y == width - 1:
        result[i] = 0.0
        return
    centre = current[i]
    around = current[i - 1] + current[i + 1] + current[i - width] + current[i + width]
    result[i] = 2.0 * centre - previous[i] + c * (around - 4.0 * centre)
"""

WAVE_CUDA = """
extern "C" __global__ void wave(int width, float c, const float* previous,
                                const float* current, float* result) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width * width) return;
  int x = i % width, y = i / width;
  if (x == 0 || y == 0 || x == width - 1 || y == width - 1) { result[i] = 0.0f; return; }
  float centre = current[i];
  float around = current[i - 1] + current[i + 1] + current[i - width] + current[i + width];
  result[i] = 2.0f * centre - previous[i] + c * (around - 4.0f * centre);
}
"""


def median_ms(action):
    action()  # warm-up
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        action()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def write_gray_png(path, pixels):
    height, width = pixels.shape
    raw = b"".join(b"\0" + row.astype(np.uint8).tobytes() for row in pixels)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def bench_render(gpu, width=1280, height=720):
    program = synbit.compile_source(render_source())
    scene = np.array([value for sphere in SPHERES for value in sphere[1:]], np.float32).view(np.uint32)
    small = (64, 36)
    reference = cpu_ref.run(program, small[0] * small[1], small, [scene.copy()])
    for backend in ("cpu", "gpu", "vulkan"):
        got = rust_core.run(program, small[0] * small[1], small, [scene.copy()], backend=backend)
        assert np.array_equal(reference, got), f"render differs from Python reference: {backend}"

    pixels = width * height
    runner = Runner(gpu, program)
    out = gpu.alloc(4 * pixels)
    scene_buffer = gpu.alloc(scene.nbytes).upload(scene)

    def synbit_frame():
        runner.launch(pixels, out, (width, height), [(scene_buffer, len(scene))])
        runner.check()

    runner.reset_status()
    times = {"synbit_cuda": median_ms(synbit_frame)}
    image = out.download(pixels)
    write_gray_png(RESULTS / "graphics_sdf.png", image.reshape(height, width))
    times["synbit_vulkan"] = statistics.median(
        rust_core.run_timed(program, pixels, (width, height), [scene.copy()], backend="vulkan")[1]
        for _ in range(5))

    differing = {}
    for name, use_sqrtf in (("cuda_cpp_newton", False), ("cuda_cpp_sqrtf", True)):
        fn = gpu.compile(render_cuda(use_sqrtf), "render")

        def frame():
            gpu.launch(fn, pixels, [out, C.c_int(width), C.c_int(height), scene_buffer, C.c_int(len(scene))])
            gpu.sync()

        times[name] = median_ms(frame)
        differing[name] = int(np.count_nonzero(out.download(pixels) != image))
    out.free()
    scene_buffer.free()
    return {"width": width, "height": height, "ms": times, "pixels_differing_from_synbit": differing,
            "instructions": len(program.code), "registers": program.n_regs,
            "source_lines": len(render_source().splitlines())}


def bench_wave(gpu, width=1024, steps=500, c=0.25):
    program = synbit.compile_source(WAVE)
    cells = width * width
    start = np.zeros(cells, np.float32)
    start[(width // 2) * width + width // 2] = 1.0
    start = start.view(np.uint32)

    def reference(side, count):
        small = np.zeros(side * side, np.uint32)
        small[(side // 2) * side + side // 2] = np.float32(1.0).view(np.uint32)
        arrays = [small.copy(), small.copy(), np.zeros_like(small)]
        for _ in range(count):
            cpu_ref.run(program, side * side, (side, c), arrays)
            arrays = arrays[1:] + arrays[:1]
        return arrays[1]

    def simulate(side, count, initial, launch, finish):
        buffers = [gpu.alloc(4 * side * side).upload(initial) for _ in range(2)]
        buffers.append(gpu.alloc(4 * side * side).zero())
        order = list(buffers)
        for _ in range(count):
            launch(side, order)
            order = order[1:] + order[:1]
        finish()
        result = order[1].download(side * side)
        for b in buffers:
            b.free()
        return result

    runner = Runner(gpu, program)
    out = gpu.alloc(4 * cells)
    fn = gpu.compile(WAVE_CUDA, "wave")

    def synbit_launch(side, order):
        runner.launch(side * side, out, (side, c), [(b, side * side) for b in order])

    def cpp_launch(side, order):
        gpu.launch(fn, side * side, [C.c_int(side), C.c_float(c), *order])

    runner.reset_status()
    small = 32
    small_start = np.zeros(small * small, np.uint32)
    small_start[(small // 2) * small + small // 2] = np.float32(1.0).view(np.uint32)
    assert np.array_equal(reference(small, 20), simulate(small, 20, small_start, synbit_launch, runner.check)), \
        "wave differs from Python reference"

    results = {}

    def timed(name, launch, finish):
        def run():
            results[name] = simulate(width, steps, start, launch, finish)
        return median_ms(run) / steps

    times = {"synbit_cuda": timed("synbit", synbit_launch, runner.check),
             "cuda_cpp": timed("cpp", cpp_launch, gpu.sync)}
    assert np.array_equal(results["synbit"], results["cpp"]), "wave differs from CUDA C++"

    buffers = [start.copy(), start.copy(), np.zeros(cells, np.uint32), np.zeros(cells, np.uint32)]
    plan = [(0, cells, (width, c), [(s + k) % 3 for k in range(3)], 3) for s in range(steps)]
    vulkan = rust_core.vulkan_steps([program], plan, buffers, repeats=5)
    assert np.array_equal(buffers[(steps + 1) % 3], results["cpp"]), "Vulkan wave differs from CUDA"
    times["synbit_vulkan"] = statistics.median(vulkan["ms"]) / steps
    out.free()
    return {"width": width, "steps": steps, "ms_per_step": times}


def main():
    gpu = Gpu()
    RESULTS.mkdir(exist_ok=True)
    data = {"gpu": gpu.name, "repeats": REPEATS, "render": bench_render(gpu), "wave": bench_wave(gpu)}
    (RESULTS / "graphics.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    render, wave = data["render"], data["wave"]
    lines = ["# Đo đồ hoạ và mô phỏng bằng SynBit", "",
             f"Card: {gpu.name}. Lấy trung vị {REPEATS} lần (Vulkan: 5 lần).",
             "Chạy lại: `.venv/Scripts/python.exe -m bench.graphics_bench`.", "",
             f"## Vẽ cảnh 3D từ công thức, {render['width']}x{render['height']}", "",
             "| Cách chạy | ms mỗi khung hình |", "|---|---|",
             *[f"| {k} | {v:.2f} |" for k, v in render["ms"].items()], "",
             f"Chương trình: {render['source_lines']} dòng, {render['instructions']} lệnh, "
             f"{render['registers']}/64 thanh ghi.",
             f"Số điểm ảnh khác bản SynBit: {render['pixels_differing_from_synbit']}.",
             "Ảnh: [graphics_sdf.png](graphics_sdf.png).", "",
             f"## Sóng 2D, lưới {wave['width']}x{wave['width']}, {wave['steps']} bước", "",
             "| Cách chạy | ms mỗi bước |", "|---|---|",
             *[f"| {k} | {v:.4f} |" for k, v in wave["ms_per_step"].items()], ""]
    (RESULTS / "graphics.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
