"""One 3D frame made of several effects: geometry, soft shadow, ambient occlusion,
reflection, then a final compose. The three middle passes only read what geometry
wrote, so they are also launched side by side on separate GPU queues.

A first pass, bins, splits space into cells and lists for each the spheres that can
change the distance there, so the other passes skip the rest without changing a bit.

    python -m bench.graphics_frame
"""
import ctypes as C
import json
import statistics
import subprocess
import sys

import numpy as np

import synbit
from bench.graphics_bench import (BLEND, MARCH_STEPS, REPEATS, RESULTS, SPHERES, median_ms, synbit_sqrt,
                                  write_gray_png)
from synbit import rust_core
from synbit.backends import Runner
from synbit.cuda import Gpu

SHADOW_STEPS = 48
SHADOW_SHARPNESS = 8.0
AO_SAMPLES = 5
AO_SPACING = 0.08
SKY = 0.1
ROUNDS = 5
OBJECT_COUNTS = (3, 12, 48, 192)
GRID = (64, 32, 64)  # cells along x, y, z; (0, 0, 0) makes every pass ask every sphere
NEAR_CAP = 64  # spheres a cell can list; a fuller cell asks every sphere
GRID_PAD = 2.0  # space kept around the objects and the camera
# Covers the error of the iterated square root, so rounding never skips a sphere.
SLACK = 0.02
CAMERA = (0.0, 0.0, -3.0)
FLOOR = -1.0
# A surface point is moved this far off the surface before a new ray starts there.
LIFT = 0.02
LIGHT = tuple(float(v) for v in np.float32([-0.45, 0.7, -0.55]) / np.linalg.norm(np.float32([-0.45, 0.7, -0.55])))
SCENE = np.array([value for sphere in SPHERES for value in sphere[1:]], np.float32).view(np.uint32)

AXES = "xyz"
# A kernel takes at most 8 arrays, so what geometry finds at a pixel is six words of `surface`.
POS = {a: f"surface[i * 6 + {k}]" for k, a in enumerate(AXES)}
NOR = {a: f"surface[i * 6 + {k + 3}]" for k, a in enumerate(AXES)}
# Cell grid: its low corner, cells per unit of length, and cell counts.
GRID_PARAMS = ", ".join([f"g{a}: f32" for a in AXES] + [f"s{a}: f32" for a in AXES]
                        + [f"cells_{a}: i32" for a in AXES])
NEAR_STRIDE = NEAR_CAP + 1  # words of `near` per cell: how many spheres, then which


def block(indent, *lines):
    return "".join(" " * indent + line + "\n" for line in lines)


def bins_source():
    """For each cell: how many spheres can matter inside it (-1 = too many to list), and which.
    A sphere cannot matter when even the closest point of the cell is a blend width farther
    from it than every point is from some sphere that comes earlier in the scene."""
    cell = (("x", "i % cells_x"), ("y", "i // cells_x % cells_y"), ("z", "i // (cells_x * cells_y)"))
    axes = [line for k, a in enumerate(AXES) for line in (
        f"    c = scene[j + {k}]",
        f"    in_{a} = max(max(lo_{a} - c, c - hi_{a}), 0.0)",
        f"    out_{a} = max(c - lo_{a}, hi_{a} - c)")]
    return (f"def bins(i: index, {GRID_PARAMS}, scene: f32s, near: i32s) -> i32:\n"
            + block(4, "if cells_x == 0:", "    return -1",
                    *[f"lo_{a} = g{a} + f32({number}) / s{a}" for a, number in cell],
                    *[f"hi_{a} = lo_{a} + 1.0 / s{a}" for a in AXES],
                    "reach = 1000.0", "count = 0", "for j in range(0, len(scene), 4):", *axes,
                    "    q = in_x * in_x + in_y * in_y + in_z * in_z")
            + synbit_sqrt("low", "q", 8)
            + block(8, f"if low - scene[j + 3] >= reach + {BLEND + SLACK}:", "    continue",
                    f"if count == {NEAR_CAP}:", f"    near[i * {NEAR_STRIDE}] = -1", "    return -1",
                    f"near[i * {NEAR_STRIDE} + 1 + count] = j", "count = count + 1",
                    "q = out_x * out_x + out_y * out_y + out_z * out_z")
            + synbit_sqrt("high", "q", 8)
            + block(8, "reach = min(reach, high - scene[j + 3])")
            + block(4, f"near[i * {NEAR_STRIDE}] = count", "return count"))


def distance(indent, normal=False):
    """Kernel code: from the point (px, py, pz) to the nearest surface, left in d
    (spheres in body, floor in ground). With normal, (nx, ny, nz) points away
    from the nearest sphere."""
    keep = [f"        n{a} = d{a}" for a in AXES] if normal else []
    inside = " and ".join(f"f{a} >= 0.0 and f{a} < f32(cells_{a})" for a in AXES)
    return (block(indent, *[f"f{a} = (p{a} - g{a}) * s{a}" for a in AXES], "count = -1", "base = 0",
                  f"if {inside}:", "    cell = i32(fx) + cells_x * (i32(fy) + cells_y * i32(fz))",
                  f"    base = cell * {NEAR_STRIDE}", "    count = near[base]",
                  "every = 0", "if count < 0:", "    every = 1", "    count = len(scene) // 4",
                  "body = 1000.0", "best = 1000.0", "for k in range(count):",
                  "    j = k * 4", "    if every == 0:", "        j = near[base + 1 + k]",
                  *[f"    d{a} = p{a} - scene[j + {k}]" for k, a in enumerate(AXES)],
                  "    q = dx * dx + dy * dy + dz * dz",
                  # A blend width or more beyond the body so far: nothing below would change.
                  f"    limit = scene[j + 3] + body + {BLEND}",
                  "    if limit > 0.0 and q >= limit * limit:", "        continue")
            + synbit_sqrt("s", "q", indent + 4)
            + block(indent, "    s = s - scene[j + 3]", "    if s < best:", "        best = s", *keep,
                    "    h = s - body", "    if h < 0.0:", "        h = -h",
                    f"    h = max({BLEND} - h, 0.0) / {BLEND}",
                    f"    body = min(body, s) - h * h * {BLEND * 0.25}",
                    f"ground = py - {FLOOR}", "d = min(body, ground)"))


def surface_normal(indent):
    """The floor faces up; a sphere's direction is scaled to length 1."""
    return (block(indent, "if ground < body:", "    nx = 0.0", "    ny = 1.0", "    nz = 0.0",
                  "q = nx * nx + ny * ny + nz * nz")
            + synbit_sqrt("length", "q", indent)
            + block(indent, *[f"n{a} = n{a} / length" for a in AXES]))


def geometry_source():
    """Which surface each pixel sees: distance along the ray (-1 = sky), point, normal."""
    return (f"def geometry(i: index, width: i32, height: i32, {GRID_PARAMS}, scene: f32s, near: i32s, "
            "surface: f32s) -> f32:\n"
            + block(4, "u = (f32(i % width) - f32(width) * 0.5) / f32(height)",
                    "v = (f32(height) * 0.5 - f32(i // width)) / f32(height)",
                    "q = u * u + v * v + 1.0")
            + synbit_sqrt("length", "q", 4)
            + block(4, "rx = u / length", "ry = v / length", "rz = 1.0 / length", "t = 0.0", "hit = 0",
                    "nx = 0.0", "ny = 0.0", "nz = 0.0", f"for step in range({MARCH_STEPS}):",
                    "    px = rx * t", "    py = ry * t", "    pz = rz * t - 3.0")
            + distance(8, normal=True)
            + block(4, "    if d < 0.002:", "        hit = 1", "        break", "    t = t + d",
                    "    if t > 12.0:", "        break", "if hit == 0:", "    return -1.0")
            + surface_normal(4)
            + block(4, *[f"{POS[a]} = p{a}" for a in AXES], *[f"{NOR[a]} = n{a}" for a in AXES],
                    "return t"))


def _lifted_origin():
    return [f"o{a} = {POS[a]} + {NOR[a]} * {LIFT}" for a in AXES]


def shadow_source():
    """How much of the light reaches each surface point (0 = in shadow)."""
    return (f"def shadow(i: index, lx: f32, ly: f32, lz: f32, {GRID_PARAMS}, depth: f32s, surface: f32s, "
            "scene: f32s, near: i32s) -> f32:\n"
            + block(4, "if depth[i] < 0.0:", "    return 1.0", *_lifted_origin(), f"t = {LIFT}", "light = 1.0",
                    f"for step in range({SHADOW_STEPS}):", *[f"    p{a} = o{a} + l{a} * t" for a in AXES])
            + distance(8)
            + block(4, "    if d < 0.001:", "        return 0.0",
                    f"    light = min(light, {SHADOW_SHARPNESS} * d / t)", "    t = t + d",
                    "    if t > 8.0:", "        break", "return light"))


def occlusion_source():
    """Ambient occlusion: corners and creases receive less light from all around."""
    return (f"def occlusion(i: index, {GRID_PARAMS}, depth: f32s, surface: f32s, "
            "scene: f32s, near: i32s) -> f32:\n"
            + block(4, "if depth[i] < 0.0:", "    return 1.0", "total = 0.0", "weight = 1.0",
                    f"for k in range({AO_SAMPLES}):", f"    reach = {AO_SPACING} * f32(k + 1)",
                    *[f"    p{a} = {POS[a]} + {NOR[a]} * reach" for a in AXES])
            + distance(8)
            + block(4, "    total = total + (reach - d) * weight", "    weight = weight * 0.6",
                    "return max(min(1.0 - 1.5 * total, 1.0), 0.0)"))


def reflection_source():
    """Brightness of whatever a mirror at each surface point would show."""
    return (f"def reflection(i: index, lx: f32, ly: f32, lz: f32, {GRID_PARAMS}, depth: f32s, surface: f32s, "
            "scene: f32s, near: i32s) -> f32:\n"
            + block(4, "far = depth[i]", "if far < 0.0:", "    return 0.0",
                    f"vx = {POS['x']} / far", f"vy = {POS['y']} / far", f"vz = ({POS['z']} + 3.0) / far",
                    "twice = 2.0 * (" + " + ".join(f"v{a} * {NOR[a]}" for a in AXES) + ")",
                    *[f"r{a} = v{a} - twice * {NOR[a]}" for a in AXES], *_lifted_origin(),
                    "t = 0.0", "nx = 0.0", "ny = 0.0", "nz = 0.0", f"for step in range({MARCH_STEPS}):",
                    *[f"    p{a} = o{a} + r{a} * t" for a in AXES])
            + distance(8, normal=True)
            + block(8, "if d < 0.002:")
            + surface_normal(12)
            + block(12, "return max(nx * lx + ny * ly + nz * lz, 0.0)")
            + block(8, "t = t + d", "if t > 8.0:", "    break")
            + block(4, f"return {SKY}"))


def compose_source():
    return (f"def compose(i: index, lx: f32, ly: f32, lz: f32, depth: f32s, surface: f32s, "
            "sun: f32s, ambient: f32s, mirror: f32s) -> u32:\n"
            + block(4, "if depth[i] < 0.0:", "    return 20",
                    "diffuse = max(" + " + ".join(f"{NOR[a]} * l{a}" for a in AXES) + ", 0.0)",
                    "glow = (0.18 + 0.2 * mirror[i]) * ambient[i] + 0.7 * diffuse * sun[i]",
                    "return u32(min(20.0 + 235.0 * glow, 255.0))"))


SCENE_DATA, DEPTH, SURFACE, SUN, AMBIENT, MIRROR, IMAGE, NEAR, COUNTS = range(9)  # buffers by number
BUFFERS = 9
# Each pass: (name, source, scalar groups, array buffers, output buffer).
PASSES = (
    ("bins", bins_source(), ("grid",), (SCENE_DATA, NEAR), COUNTS),
    ("geometry", geometry_source(), ("size", "grid"), (SCENE_DATA, NEAR, SURFACE), DEPTH),
    ("shadow", shadow_source(), ("light", "grid"), (DEPTH, SURFACE, SCENE_DATA, NEAR), SUN),
    ("occlusion", occlusion_source(), ("grid",), (DEPTH, SURFACE, SCENE_DATA, NEAR), AMBIENT),
    ("reflection", reflection_source(), ("light", "grid"), (DEPTH, SURFACE, SCENE_DATA, NEAR), MIRROR),
    ("compose", compose_source(), ("light",), (DEPTH, SURFACE, SUN, AMBIENT, MIRROR), IMAGE),
)
NAMES = tuple(p[0] for p in PASSES)
INDEPENDENT = ("shadow", "occlusion", "reflection")


def grid_scalars(scene, grid):
    """A box around the camera, the floor and every whole sphere of the scene, cut into `grid` cells."""
    spheres = scene[:len(scene) // 4 * 4].view(np.float32).reshape(-1, 4)
    points = np.array([CAMERA, (0.0, FLOOR, 0.0)], np.float32)
    low = np.concatenate([points, spheres[:, :3] - spheres[:, 3:]]).min(axis=0) - GRID_PAD
    high = np.concatenate([points, spheres[:, :3] + spheres[:, 3:]]).max(axis=0) + GRID_PAD
    per_unit = np.float32(grid) / (high - low)
    return (*map(float, low), *map(float, per_unit), *grid)


def plan(programs, width, height, scene, grid=GRID):
    """Every pass as (program number, threads, scalars, array buffers, output buffer)."""
    pixels = width * height
    cells = grid[0] * grid[1] * grid[2]
    groups = {"size": (width, height), "light": LIGHT, "grid": grid_scalars(scene, grid)}
    steps = []
    for number, (name, _, wanted, arrays, out) in enumerate(PASSES):
        scalars = tuple(value for group in wanted for value in groups[group])
        assert len(scalars) == len(programs[number].scalars)
        steps.append((number, max(cells, 1) if name == "bins" else pixels, scalars, arrays, out))
    sizes = [pixels] * BUFFERS
    sizes[SCENE_DATA] = len(scene)
    sizes[SURFACE] = pixels * 6
    sizes[NEAR] = max(cells * NEAR_STRIDE, 1)
    sizes[COUNTS] = max(cells, 1)
    return steps, sizes


def compile_passes():
    return [synbit.compile_source(source) for _, source, *_ in PASSES]


def render(programs, width, height, run, scene=SCENE, grid=GRID):
    """Run the passes one by one with `run(program, threads, scalars, arrays)`.
    Returns every buffer, so backends can be compared pass by pass."""
    steps, sizes = plan(programs, width, height, scene, grid)
    buffers = [scene.copy()] + [np.zeros(size, np.uint32) for size in sizes[1:]]
    for number, threads, scalars, arrays, out in steps:
        # The runners update the arrays they are given, so what a pass wrote is kept.
        buffers[out][:] = run(programs[number], threads, scalars, [buffers[a] for a in arrays])
    return buffers


class CudaFrame:
    """All passes resident on the GPU. draw(queues) gives each independent pass its own queue."""

    def __init__(self, gpu, programs, width, height, scene=SCENE, grid=GRID):
        self.gpu = gpu
        self.steps, self.sizes = plan(programs, width, height, scene, grid)
        self.buffers = [gpu.alloc(4 * size).zero() for size in self.sizes]
        self.buffers[0].upload(scene)
        self.runners = [Runner(gpu, program) for program in programs]
        for runner in self.runners:
            runner.reset_status()

    def launch(self, number):
        _, threads, scalars, arrays, out = self.steps[number]
        self.runners[number].launch(threads, self.buffers[out], scalars,
                                    [(self.buffers[a], self.sizes[a]) for a in arrays])

    def launch_on(self, number, queue):
        """Repeat an earlier launch() on another queue; its argument blocks are already on the GPU."""
        _, threads, _, _, out = self.steps[number]
        runner = self.runners[number]
        self.gpu.launch(runner.fn, threads, [self.buffers[out], runner.status, runner.table, runner.lens,
                                             runner.scalars, C.c_uint32(0), C.c_uint32(threads)], stream=queue)

    def draw(self, queues=None):
        self.launch(NAMES.index("bins"))
        self.launch(NAMES.index("geometry"))
        self.gpu.sync()
        for position, name in enumerate(INDEPENDENT):
            if queues:
                self.launch_on(NAMES.index(name), queues[position])
            else:
                self.launch(NAMES.index(name))
        self.gpu.sync()
        self.launch(NAMES.index("compose"))
        self.gpu.sync()

    def prepare(self):
        """Put every pass's argument blocks on the GPU, which launch_on() relies on."""
        self.draw()
        self.check()

    def check(self):
        for runner in self.runners:
            runner.check()

    def read(self, number):
        return self.buffers[number].download(self.sizes[number])

    def free(self):
        for b in self.buffers:
            b.free()


def crowd(count):
    """The spheres of the picture plus smaller ones scattered around them, `count` in all."""
    extra = np.random.default_rng(0).uniform((-2.5, -0.8, -0.5, 0.1), (2.5, 1.2, 2.0, 0.3),
                                             (count - len(SPHERES), 4)).astype(np.float32)
    return np.concatenate([SCENE, extra.ravel().view(np.uint32)])


def crowd_frame_ms(gpu, programs, width, height, count):
    """Frame time with every pass asking every sphere, and with the cell lists."""
    frames = {label: CudaFrame(gpu, programs, width, height, crowd(count), grid)
              for label, grid in (("every_sphere", (0, 0, 0)), ("cells", GRID))}
    for frame in frames.values():
        frame.prepare()
    rounds = {label: [] for label in frames}
    for _ in range(ROUNDS):  # alternate, so a change in outside GPU load hits both alike
        for label, frame in frames.items():
            rounds[label].append(median_ms(frame.draw))
    times = {label: statistics.median(ms) for label, ms in rounds.items()}
    every, cells = (frames[label].read(IMAGE) for label in frames)
    times["pixels_changed"] = int(np.count_nonzero(every != cells))
    for frame in frames.values():
        frame.free()
    return times


def measure(gpu, programs, width, height):
    frame = CudaFrame(gpu, programs, width, height)
    queues = [gpu.stream() for _ in INDEPENDENT]
    frame.prepare()

    def one(number):
        def run():
            frame.launch(number)
            gpu.sync()
        return run

    passes = {name: median_ms(one(number)) for number, name in enumerate(NAMES)}
    expected = [frame.read(number) for number in range(BUFFERS)]
    for number in range(1, BUFFERS):  # so stale results cannot pass the comparison below
        frame.buffers[number].zero()
    frame.draw(queues)
    frame.check()
    for number in range(BUFFERS):
        assert np.array_equal(expected[number], frame.read(number)), f"buffer {number} differs side by side"
    in_turn, side_by_side = [], []
    for _ in range(ROUNDS):  # alternate, so a change in outside GPU load hits both alike
        in_turn.append(median_ms(frame.draw))
        side_by_side.append(median_ms(lambda: frame.draw(queues)))
    for queue in queues:
        gpu.free_stream(queue)
    image = expected[IMAGE]
    frame.free()
    return {"width": width, "height": height, "pass_ms": passes,
            "frame_ms_in_turn": statistics.median(in_turn),
            "frame_ms_side_by_side": statistics.median(side_by_side),
            "rounds_in_turn": in_turn, "rounds_side_by_side": side_by_side}, image


def vulkan_frame_ms(programs, width, height, expected):
    steps, sizes = plan(programs, width, height, SCENE)
    buffers = [SCENE.copy()] + [np.zeros(size, np.uint32) for size in sizes[1:]]
    result = rust_core.vulkan_steps(programs, steps, buffers, repeats=5)
    assert np.array_equal(buffers[IMAGE], expected), "Vulkan frame differs from CUDA"
    return statistics.median(result["ms"])


def gpu_load():
    """Percent of the GPU busy before measuring (other programs share it); None if unknown."""
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True, timeout=30).stdout
        return int(text.splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def main():
    load = gpu_load()
    gpu = Gpu()
    programs = compile_passes()
    RESULTS.mkdir(exist_ok=True)
    sizes = []
    for width, height in ((320, 180), (1280, 720), (1920, 1080)):
        result, image = measure(gpu, programs, width, height)
        result["frame_ms_vulkan"] = vulkan_frame_ms(programs, width, height, image)
        sizes.append(result)
    write_gray_png(RESULTS / "graphics_frame.png", image.reshape(height, width))
    objects = {count: crowd_frame_ms(gpu, programs, width, height, count) for count in OBJECT_COUNTS}
    data = {"gpu": gpu.name, "gpu_busy_percent_before": load, "repeats": REPEATS, "rounds": ROUNDS,
            "frame_ms_by_objects": {"width": width, "height": height, "ms": objects},
            "grid": GRID, "near_cap": NEAR_CAP,
            "registers": {name: p.n_regs for name, p in zip(NAMES, programs)},
            "instructions": {name: len(p.code) for name, p in zip(NAMES, programs)}, "sizes": sizes}
    (RESULTS / "graphics_frame.json").write_text(json.dumps(data, indent=2), encoding="utf8")

    labels = [f"{s['width']}x{s['height']}" for s in sizes]
    rows = [*[(name, [s["pass_ms"][name] for s in sizes]) for name in NAMES],
            ("cả khung, lần lượt", [s["frame_ms_in_turn"] for s in sizes]),
            ("cả khung, ba phần giữa chạy song song", [s["frame_ms_side_by_side"] for s in sizes]),
            ("cả khung, Vulkan (lần lượt)", [s["frame_ms_vulkan"] for s in sizes])]
    lines = ["# Một khung hình 3D nhiều hiệu ứng trên SynBit", "",
             f"Card: {gpu.name}; đang bận {load}% trước khi đo (dùng chung với việc khác). "
             f"CUDA lấy trung vị {REPEATS} lần, Vulkan 5 lần.",
             "Chạy lại: `.venv/Scripts/python.exe -m bench.graphics_frame`.", "",
             "Thời gian (ms). Muốn đạt 60 khung/giây thì cả khung phải dưới 16,7 ms.", "",
             "| Phần | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|",
             *[f"| {name} | " + " | ".join(f"{v:.3f}" for v in values) + " |" for name, values in rows], "",
             f"## Thêm vật thể, {width}x{height}", "",
             "| Số quả cầu | hỏi mọi quả (ms) | chỉ hỏi quả trong ô (ms) | điểm ảnh khác nhau |", "|---" * 4 + "|",
             *[f"| {count} | {t['every_sphere']:.2f} | {t['cells']:.2f} | {t['pixels_changed']} |"
               for count, t in objects.items()], "",
             "Ảnh: [graphics_frame.png](graphics_frame.png).", ""]
    (RESULTS / "graphics_frame.md").write_text("\n".join(lines), encoding="utf8")
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console default cannot print Vietnamese
    print("\n".join(lines))


if __name__ == "__main__":
    main()
