"""Time Cards against one card over the same data.

    python bench/multi_bench.py                     # every graphics card
    python bench/multi_bench.py --devices 0 0       # one card twice: the cost of splitting

Median of --repeat runs after one warm-up run; input and output in host memory.
"""
import argparse
import statistics
import time

import numpy as np

from synbit.blocks import CARDS, Flow
from synbit.multi import Cards


def median_ms(call, repeat):
    call()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        call()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=CARDS, default="gpu")
    parser.add_argument("--devices", type=int, nargs="+", help="card indexes (default: all)")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1 << 22, 1 << 24, 1 << 26])
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    cards = Cards(args.backend, args.devices)
    one = Cards(args.backend, cards.devices[:1])
    print(f"backend={args.backend} cards={list(zip(cards.devices, cards.names))} seed={args.seed}")
    flow = Flow("f32").filter("x > 0.0").map("x * x")
    for size in args.sizes:
        data = np.random.default_rng(args.seed).standard_normal(size, np.float32)
        for name in ("reduce", "collect", "scan"):
            used = Flow("f32") if name == "scan" else flow
            alone = median_ms(lambda: getattr(one, name)(used, data), args.repeat)
            shared = median_ms(lambda: getattr(cards, name)(used, data), args.repeat)
            print(f"{size:>10} {name:<8} one card {alone:8.1f} ms   split {shared:8.1f} ms")


if __name__ == "__main__":
    main()
