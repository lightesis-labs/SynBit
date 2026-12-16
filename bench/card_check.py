"""Check every graphics card Vulkan finds on this machine, bit for bit, and time it.

    python bench/card_check.py                  # every card
    python bench/card_check.py --device 1       # one card, by the number in the list
    python bench/card_check.py --no-speed --out results/card_check/laptop.json

Needs only an installed synbit (or this repository) and NumPy, so it also runs on a borrowed
machine. Small inputs are compared with the Python interpreter, the independent reference; the
table operations with synbit.tables on the CPU. A card that refuses to open (it cannot promise
exact float results) is reported as refused, not as passed.
"""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synbit import cpu_ref, rust_core, tables  # noqa: E402
from synbit.compiler import compile_source  # noqa: E402

SEED = 2026
N = 3000                     # threads of one check: several groups and a part of one

FLOATS = """
def floats(i: index, a: f32s, b: f32s, out: f32s):
    out[i] = a[i] / b[i] + a[i] * b[i] - sqrt(abs(a[i]))
"""
MATH = """
def math(i: index, a: f32s, b: f32s, out: f32s):
    out[i] = exp(a[i] / 16.0) + log(abs(a[i])) + sin(a[i]) + cos(b[i]) + pow(abs(a[i]), 0.5)
"""
INTEGERS = """
def integers(i: index, a: i32s, b: i32s, out: i32s):
    d = b[i] | 1
    out[i] = a[i] * b[i] + a[i] // d + a[i] % d + (a[i] >> (b[i] & 31)) + (a[i] << (b[i] & 7))
"""
BITS = """
def bits(i: index, a: u32s, b: u32s, out: i32s):
    out[i] = popcount(a[i]) * 100000 + dot4(a[i], b[i])
"""
LOOPS = """
def loops(i: index, a: u32s, out: u32s):
    x = a[i] % 100000 + 1
    steps = u32(0)
    while x > 1:
        if x % 2:
            x = 3 * x + 1
        else:
            x = x // 2
        steps += 1
    out[i] = steps
"""
ATOMICS = """
def atomics(i: index, a: i32s, counts: i32s, low: i32s, high: i32s):
    atomic_add(counts, a[i] & 63, 1)
    atomic_min(low, a[i] & 7, a[i])
    atomic_max(high, a[i] & 7, a[i])
"""
SHARED = """
def shared_sum(i: index, a: u32s, out: u32s):
    tile: u32s = shared(256)
    lane = i % 256
    tile[lane] = a[i]
    barrier()
    step = 128
    while step > 0:
        if lane < step:
            tile[lane] = tile[lane] + tile[lane + step]
        barrier()
        step = step // 2
    out[i] = tile[0]
"""
OUTSIDE = """
def outside(i: index, a: u32s, out: u32s):
    out[i] = a[i + 1]
"""
ENDLESS = """
def endless(i: index, out: u32s):
    x = u32(1)
    while x > 0:
        x = x | 1
    out[i] = x
"""


def words(values):
    return np.ascontiguousarray(values).view(np.uint32).copy()


def inputs():
    """The values of every check: random ones with the awkward ones of each type among them."""
    rng = np.random.default_rng(SEED)
    special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-45, -1e-45, 1.1754942e-38,
                        1.0, -1.0, 3.4e38, -3.4e38, 1.0000001, 8192.5], np.float32)
    floats = [np.resize(special, N), np.resize(np.repeat(special, special.size), N)]
    for f in floats:
        f[N // 2:] = (rng.standard_normal(N - N // 2) * 100).astype(np.float32)
    edges = np.array([0, 1, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 0x80808080, 0x7F7F7F7F, 31], np.uint32)
    integers = [np.resize(edges, N), np.resize(np.repeat(edges, edges.size), N)]
    for v in integers:
        v[N // 2:] = rng.integers(0, 2**32, N - N // 2, dtype=np.uint32)
    return floats, integers


def programs():
    """name -> (program, arrays): every array is compared after the run."""
    floats, (a, b) = inputs()
    x, y = (words(f) for f in floats)
    out = np.zeros(N, np.uint32)
    low, high = np.full(8, 0x7FFFFFFF, np.uint32), np.full(8, 0x80000000, np.uint32)
    whole = a[:N // 256 * 256]
    return {
        "float arithmetic": (FLOATS, N, [x, y, out]),
        "float functions": (MATH, N, [x, y, out]),
        "integer arithmetic": (INTEGERS, N, [a, b, out]),
        "popcount and dot4": (BITS, N, [a, b, out]),
        "loops and branches": (LOOPS, N, [a, out]),
        "atomics": (ATOMICS, N, [a, np.zeros(64, np.uint32), low, high]),
        "shared memory": (SHARED, whole.size, [whole, np.zeros(whole.size, np.uint32)]),
    }


def check_programs(device):
    for name, (source, n, arrays) in programs().items():
        program = compile_source(source)
        wanted = [v.copy() for v in arrays]
        cpu_ref.run(program, n, arrays=wanted)

        def run(program=program, n=n, arrays=arrays, wanted=wanted):
            got = [v.copy() for v in arrays]
            rust_core.run(program, n, arrays=got, backend="vulkan", device=device)
            for index, (g, w) in enumerate(zip(got, wanted)):
                differ = np.flatnonzero(g != w)
                if differ.size:
                    at = differ[0]
                    raise AssertionError(f"array {index}: {differ.size} words differ, first at {at}: "
                                         f"{g[at]:#010x}, expected {w[at]:#010x}")
        yield name, run


def check_faults(device):
    for name, source, arrays, expected, budget in (
            ("index outside an array is reported", OUTSIDE, 2, "out of bounds", 1 << 24),
            ("endless loop is stopped", ENDLESS, 1, "budget", 2000)):
        program = compile_source(source, budget=budget)

        def run(program=program, arrays=arrays, expected=expected):
            try:
                rust_core.run(program, 512, arrays=[np.zeros(512, np.uint32) for _ in range(arrays)],
                              backend="vulkan", device=device)
            except rust_core.RustError as error:
                if expected not in str(error):
                    raise
                return
            raise AssertionError("no fault was reported")
        yield name, run


class Kept:
    """Arrays kept on one card, for the table operations."""

    def __init__(self, device):
        self.ctx = rust_core.vulkan_resident("open", device=device)["ctx"]
        self.last = 0

    def new(self):
        self.last += 1
        return self.last

    def put(self, values):
        id = self.new()
        rust_core.vulkan_resident("upload", words(values), ctx=self.ctx, id=id)
        return id

    def get(self, id, size, dtype):
        out = np.empty(size, np.uint32)
        rust_core.vulkan_resident("download", out, ctx=self.ctx, id=id)
        return out.view(dtype)

    def call(self, op, **request):
        return rust_core.vulkan_resident(op, ctx=self.ctx, **request)

    def close(self):
        rust_core.vulkan_resident("close", ctx=self.ctx)


def same(got, wanted, what):
    wanted = np.asarray(wanted)
    if got.shape != wanted.shape or not np.array_equal(got.view(np.uint32), wanted.view(np.uint32)):
        raise AssertionError(f"{what} differs from the CPU result")


def check_tables(device):
    rng = np.random.default_rng(SEED)
    keys = rng.integers(-500, 500, 70_001, dtype=np.int32)
    amounts = rng.standard_normal(70_001).astype(np.float32)
    right = rng.integers(-500, 500, 900, dtype=np.int32)

    def sort():
        card = Kept(device)
        try:
            out = card.new()
            card.call("sort", values=card.put(amounts), kind="f32", out=out)
            same(card.get(out, amounts.size, np.float32), tables.sort(amounts, backend="cpu"), "order")
        finally:
            card.close()

    def group():
        card = Kept(device)
        try:
            out = {name: card.new() for name in ("key", "count", "add")}
            rows = card.call("group_by", keys=card.put(keys), kind="i32", values=card.put(amounts),
                             values_kind="f32", ops=["add"], out=out)["rows"]
            wanted = tables.group_by(keys, amounts, ("add",), backend="cpu")
            for name, dtype in (("key", np.int32), ("count", np.uint32), ("add", np.float32)):
                same(card.get(out[name], rows, dtype), wanted[name], name)
        finally:
            card.close()

    def join():
        card = Kept(device)
        try:
            out = [card.new(), card.new()]
            rows = card.call("join", left=card.put(keys[:5000]), right=card.put(right), kind="i32",
                             how="left", out=out)["rows"]
            wanted = tables.join(keys[:5000], right, "left", backend="cpu")
            for id, column in zip(out, wanted):
                same(card.get(id, rows, np.int32), column, "row numbers")
        finally:
            card.close()

    yield from (("sort a table", sort), ("group a table", group), ("join two tables", join))


def median_ms(call, rounds=8):
    times = []
    for _ in range(rounds):
        start = time.perf_counter()
        call()
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times[1:]), 2)       # the first also compiles


def speed(device):
    """Milliseconds on this card (None) or on the CPU (device None), copies included."""
    rng = np.random.default_rng(SEED)
    floats = [words(rng.random(1 << 22, np.float32) + 0.5) for _ in range(2)]
    starts = rng.integers(0, 2**32, 1 << 20, dtype=np.uint32)
    keys = rng.integers(0, 2**32, 1 << 22, dtype=np.uint32)
    where = {"backend": "cpu"} if device is None else {"backend": "vulkan", "device": device}
    found = {}
    for name, source, n, arrays in (
            ("arithmetic on 4M numbers", FLOATS, 1 << 22, floats + [np.zeros(1 << 22, np.uint32)]),
            ("loops, 1M threads", LOOPS, 1 << 20, [starts, np.zeros(1 << 20, np.uint32)])):
        program = compile_source(source)
        found[name] = median_ms(lambda: rust_core.run(program, n, arrays=arrays, **where))
    if device is None:
        found["sort 4M numbers"] = median_ms(lambda: tables.sort(keys, backend="cpu"))
    else:
        card = Kept(device)
        try:
            held, out = card.put(keys), card.new()
            found["sort 4M numbers"] = median_ms(
                lambda: card.call("sort", values=held, kind="u32", out=out))
        finally:
            card.close()
    return found


def check_device(device, timed):
    report = {"checks": {}}
    try:
        rust_core.vulkan_resident("features", device=device)
    except rust_core.RustError as error:
        report["refused"] = str(error)
        return report
    for check in (check_programs, check_faults, check_tables):
        for name, run in check(device):
            try:
                run()
                report["checks"][name] = "ok"
            except Exception as error:      # one broken check must not hide the others
                report["checks"][name] = f"{type(error).__name__}: {error}"
    if timed:
        try:
            report["ms"] = speed(device)
        except Exception as error:
            report["speed_failed"] = f"{type(error).__name__}: {error}"
    return report


def passed(report):
    return "refused" not in report and all(v == "ok" for v in report["checks"].values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", type=int, help="number of one card; default: every card")
    parser.add_argument("--no-speed", action="store_true")
    parser.add_argument("--out", default="card_check.json", help="where to write the full report")
    args = parser.parse_args(argv)

    try:
        devices = rust_core.vulkan_resident("devices")
    except rust_core.RustError as error:
        print(f"Vulkan is not usable on this machine: {error}\nInstall or update the graphics driver.")
        return 2
    if args.device is not None and not 0 <= args.device < len(devices):
        print(f"No card number {args.device}: there are {len(devices)}.")
        return 2
    chosen = range(len(devices)) if args.device is None else [args.device]
    if not devices:
        print("Vulkan lists no card on this machine.")
        return 2

    found = {"machine": platform.platform(), "processor": platform.processor(), "seed": SEED, "cards": []}
    for index in chosen:
        card = devices[index]
        print(f"\nCard {index}: {card['name']} ({card['kind']})", flush=True)
        report = {"index": index, **card, **check_device(index, not args.no_speed)}
        found["cards"].append(report)
        if "refused" in report:
            print(f"  REFUSED by SynBit: {report['refused']}")
            continue
        for name, result in report["checks"].items():
            print(f"  {'ok  ' if result == 'ok' else 'FAIL'} {name}" + ("" if result == "ok" else f": {result}"))
        print("  RESULT:", "all identical to the CPU" if passed(report) else "NOT identical - please send the report")
    if not args.no_speed:
        found["cpu_ms"] = speed(None)
        print("\nMilliseconds (lower is faster):")
        for name, cpu in found["cpu_ms"].items():
            line = "".join(f"  card {r['index']}: {r['ms'][name]}" for r in found["cards"] if "ms" in r)
            print(f"  {name:28}{line}  processor: {cpu}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(f"\nFull report: {out.resolve()}")
    return 0 if all(passed(r) for r in found["cards"]) else 1


if __name__ == "__main__":
    sys.exit(main())
