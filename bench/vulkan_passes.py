"""Đo từng phần của khung hình bằng cách chạy lần lượt các đoạn đầu.

    python -m bench.vulkan_passes [width height] [--frame] [--repeats 21]
"""
import argparse
import hashlib
import json
import statistics

import numpy as np

from bench import graphics_frame as gf
from synbit import rust_core


def measure(programs, width, height, count, repeats, device):
    steps, sizes = gf.plan(programs, width, height, gf.SCENE)
    buffers = [gf.SCENE.copy()] + [np.zeros(size, np.uint32) for size in sizes[1:]]
    result = rust_core.vulkan_steps(programs, steps[:count], buffers, repeats=repeats + 3, device=device)
    wall, gpu = result["ms"][3:], result["gpu_ms"][3:]
    stats = {"prefix_wall_ms": statistics.median(wall), "wall_p95_ms": float(np.percentile(wall, 95)),
             "prefix_gpu_ms": statistics.median(gpu) if gpu else None}
    if count == len(gf.NAMES):
        stats["image_sha256"] = hashlib.sha256(buffers[gf.IMAGE]).hexdigest()
        digest = hashlib.sha256()
        for array in buffers:
            digest.update(array)
        stats["buffers_sha256"] = digest.hexdigest()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int, nargs="?", default=1920)
    parser.add_argument("height", type=int, nargs="?", default=1080)
    parser.add_argument("--frame", action="store_true", help="Chỉ đo cả khung")
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    if min(args.width, args.height, args.repeats) < 1:
        parser.error("Kích thước và số lượt phải dương")
    programs = gf.compile_passes()
    previous = 0.0
    out = {}
    for count, name in enumerate(gf.NAMES, 1):
        if args.frame and count < len(gf.NAMES):
            continue
        stats = measure(programs, args.width, args.height, count, args.repeats, args.device)
        out[name] = stats
        gpu = stats["prefix_gpu_ms"]
        if not args.frame and gpu is not None:
            stats["pass_gpu_ms"] = gpu - previous
            previous = gpu
    print(json.dumps({**vars(args), "passes": out}))


if __name__ == "__main__":
    main()
