"""Where a card starts to beat NumPy on this machine: the size that tables.HOST_ROWS holds.

Sort, group-by, join and top-k compute small inputs with NumPy, because every launch of a kernel
costs a fixed time that a small input does not repay. How small is "small" depends on the card,
the driver and the processor, so it is measured instead of guessed:

    python -m synbit.calibrate            # measure, print, save for this machine
    python -m synbit.calibrate --show     # print what is saved

Each operation is timed through the library itself in both modes, on the same NumPy input and
with the result read back: once with every call sent to the card (HOST_ROWS = 0) and once with
every call computed here. The input size at which the card is faster, and stays faster for all
larger sizes measured, is the crossover of that operation. Sort, group-by and join share one
limit per backend, the lower median of their crossovers (sorting pays off earlier than joining;
the per-operation values are saved too). Top-k has a limit of its own, under the key
"top_k:<backend>": a card has to read the whole array, but NumPy selects k of it faster than it
sorts, so the card pays off only at far larger sizes.

Order of precedence in tables.HOST_ROWS: the SYNBIT_HOST_ROWS environment variable, then the file
saved for this machine (SYNBIT_CALIBRATION or ~/.synbit/host_rows.json), then the built-in
values. The file is tied to the machine's network name, not to the card or driver: measure again
after changing either.
"""
import argparse
import datetime
import json
import os
import platform
import statistics
import time
import warnings
from pathlib import Path

import numpy as np

SIZES = tuple(1 << p for p in range(12, 21))   # 4096 .. about a million rows
TOP_K_SIZES = tuple(1 << p for p in range(12, 25))   # .. 16.8 million: where top-k turns
TOP_K = 100
SEED = 2026
_NO_LIMIT = 1 << 62                            # larger than any input: every call stays here


def path():
    given = os.environ.get("SYNBIT_CALIBRATION")
    return Path(given) if given else Path.home() / ".synbit" / "host_rows.json"


def saved_limits():
    """{backend: rows} saved for this machine, or {} when there is nothing usable."""
    file = path()
    if not file.exists():
        return {}
    try:
        data = json.loads(file.read_text(encoding="utf8"))
        if data["machine"] != platform.node():
            return {}
        return {backend: int(rows) for backend, rows in data["rows"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        warnings.warn(f"ignoring the calibration file {file}: {error!r}", stacklevel=2)
        return {}


def save(result):
    file = path()
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(result, indent=1), encoding="utf8")
    return file


def crossover(sizes, host_ms, card_ms):
    """Largest size that is still left to the host: just below the first size from which the card
    is faster at every size after it. 0 when the card wins from the first size; the last size
    when it never wins (the real crossover is above what was measured)."""
    first = len(sizes)
    for index in range(len(sizes) - 1, -1, -1):
        if card_ms[index] >= host_ms[index]:
            break
        first = index
    return sizes[first - 1] if first else 0


def inputs(n):
    """Random i32 keys over the full range, group keys (about n/100 groups) with values, and a
    join of n rows against n/16 distinct keys."""
    rng = np.random.default_rng(SEED)
    keys = rng.integers(-2**31, 2**31 - 1, n, dtype=np.int32)
    groups = rng.integers(0, max(n // 100, 1), n, dtype=np.int32)
    values = rng.integers(0, 1000, n, dtype=np.int32)
    right = np.arange(max(n // 16, 1), dtype=np.int32)
    left = rng.integers(0, right.size, n, dtype=np.int32)
    return keys, groups, values, left, right


def _read(result):
    """Everything a call returns, read to the host: a call is only done when its result is."""
    from .blocks import DeviceArray
    if isinstance(result, DeviceArray):
        return result.get()
    if isinstance(result, dict):
        return {name: _read(column) for name, column in result.items()}
    if isinstance(result, tuple):
        return tuple(_read(part) for part in result)
    return result


def _median_ms(call, repeats):
    _read(call())
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        _read(call())
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def _operations(backend):
    """{name: (sizes to time, rows -> arguments, call)}; one limit key per group of operations."""
    from . import selection, tables
    return {
        "sort": (SIZES, lambda n: inputs(n)[:1], lambda keys: tables.argsort(keys, backend)),
        "group_by": (SIZES, lambda n: inputs(n)[1:3],
                     lambda groups, values: tables.group_by(groups, values, ("add",), backend)),
        "join": (SIZES, lambda n: inputs(n)[3:], lambda left, right: tables.join(left, right, backend=backend)),
        "top_k": (TOP_K_SIZES, lambda n: inputs(n)[:1], lambda keys: selection.top_k(keys, TOP_K, backend)),
    }


def limit_key(operation, backend):
    """The tables.HOST_ROWS key an operation is decided by."""
    return f"top_k:{backend}" if operation == "top_k" else backend


def measure_backend(backend, repeats=5, only=None, scale=None, resident=False):
    """{"rows": {limit key: rows}, "crossovers": {operation: rows}, "timings_ms": ...} of one card
    backend. `only` restricts the operations; sizes above `scale` rows are dropped (for tests).
    `resident` puts the inputs on the card before timing: the card then pays no upload, while the
    host mode has to read them back first. Results are read back in both cases."""
    from . import tables
    from .blocks import put
    operations = {name: spec for name, spec in _operations(backend).items() if only is None or name in only}
    kept = dict(tables.HOST_ROWS)
    timings = {}
    try:
        for name, (sizes, prepare, call) in operations.items():
            sizes = [n for n in sizes if scale is None or n <= scale]
            timings[name] = {"sizes": sizes, "host": [], "card": []}
            for n in sizes:
                arguments = prepare(n)
                if resident:
                    arguments = [put(a, backend) for a in arguments]
                try:
                    for mode, limit in (("host", _NO_LIMIT), ("card", 0)):
                        tables.HOST_ROWS[limit_key(name, backend)] = limit
                        timings[name][mode].append(_median_ms(lambda: call(*arguments), repeats))
                finally:
                    if resident:
                        for a in arguments:
                            a.free()
    finally:
        tables.HOST_ROWS.clear()
        tables.HOST_ROWS.update(kept)
    crossovers = {name: crossover(t["sizes"], t["host"], t["card"]) for name, t in timings.items()}
    shared = [rows for name, rows in crossovers.items() if name != "top_k"]
    rows = {}
    if shared:
        rows[backend] = int(statistics.median_low(shared))
    if "top_k" in crossovers:
        rows[limit_key("top_k", backend)] = crossovers["top_k"]
    return {"rows": rows, "crossovers": crossovers,
            "timings_ms": {name: {"sizes": t["sizes"], **{mode: [round(v, 3) for v in t[mode]]
                                                         for mode in ("host", "card")}}
                           for name, t in timings.items()}}


def measure(backends=("gpu", "vulkan"), repeats=5, only=None, scale=None, resident=False):
    """Measure every backend that runs here. A backend that cannot run is listed in "skipped"
    with the reason, never given a limit."""
    from .blocks import put
    result = {"machine": platform.node(), "processor": platform.processor(),
              "date": datetime.date.today().isoformat(), "seed": SEED, "repeats": repeats,
              "resident": resident,
              "rows": {}, "backends": {}, "skipped": {}}
    for backend in backends:
        try:
            put(np.zeros(1, np.int32), backend).free()
        except Exception as error:  # an absent card or driver fails in many ways: report which
            result["skipped"][backend] = f"{type(error).__name__}: {error}"
            continue
        result["backends"][backend] = measure_backend(backend, repeats, only, scale, resident)
        result["rows"].update(result["backends"][backend]["rows"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backends", nargs="+", default=["gpu", "vulkan"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--resident", action="store_true",
                        help="inputs already on the card (measure only; never saved)")
    parser.add_argument("--out", help="also write the full result (with timings) to this file")
    parser.add_argument("--show", action="store_true", help="print the saved limits and stop")
    parser.add_argument("--no-save", action="store_true", help="measure and print only")
    args = parser.parse_args()
    if args.show:
        print(json.dumps({"file": str(path()), "rows": saved_limits()}, indent=1))
        return
    result = measure(args.backends, repeats=args.repeats, resident=args.resident)
    print(json.dumps({k: v for k, v in result.items() if k != "backends"}, indent=1))
    for backend, data in result["backends"].items():
        print(backend, "crossovers", data["crossovers"], flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf8")
    if not args.no_save and not args.resident and result["rows"]:
        print("saved", save(result))


if __name__ == "__main__":
    main()
