"""Logging and debugging that cost nothing while a program runs.

Nothing here touches the kernels. A run only adds a few counters per call (never per
thread). When a run faults, the inputs are saved as a bundle and the CPU reference
replays them to name the thread and instruction; see docs/TU_VAN_LOG_DEBUG.md.

Settings come from the environment, so a deployment changes them without code:
  SYNBIT_DEBUG_DIR            folder for fault bundles; unset = no bundles are written
  SYNBIT_DEBUG_BUNDLE_BYTES   largest bundle to write (default 256 MiB)
  SYNBIT_DEBUG_KEEP           bundles kept in the folder, oldest removed first (default 20)
  SYNBIT_DEBUG_LOCATE_THREADS most threads the replay checks to find the fault (default 65536)

Replay a bundle:  python -m synbit.diagnostics replay FILE [--trace THREAD] [--races]
"""
import argparse
import hashlib
import json
import logging
import os
import platform
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import cpu_ref, races
from .cpu_ref import FAULTS
from .isa import Program

log = logging.getLogger("synbit")
log.addHandler(logging.NullHandler())   # a library stays silent until the application opts in

BUNDLE_FORMAT = 1
DEFAULT_BUNDLE_BYTES = 256 << 20
DEFAULT_KEEP = 20
DEFAULT_LOCATE_THREADS = 1 << 16


def _setting(name, default):
    return int(os.environ.get(name, default))


class Counters:
    """Per-backend call totals. One lock-protected update per call, never per thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self._values = {}

    def add(self, backend, **amounts):
        with self._lock:
            row = self._values.setdefault(backend, {})
            for name, amount in amounts.items():
                row[name] = row.get(name, 0) + amount

    def snapshot(self):
        with self._lock:
            return {backend: dict(row) for backend, row in self._values.items()}

    def reset(self):
        with self._lock:
            self._values.clear()


COUNTERS = Counters()

_launch_lock = threading.Lock()
_launch_count = 0


def next_launch():
    """Number of the next launch, unique in this process. Launches are asynchronous, so a fault
    found at the next wait can only be tied to a range of these numbers."""
    global _launch_count
    with _launch_lock:
        _launch_count += 1
        return _launch_count


def is_fault(error):
    """True for a kernel fault from any backend: the Python Fault, or the Rust error that
    carries one of the fault names all backends share (backends.FAULTS)."""
    return isinstance(error, cpu_ref.Fault) or any(str(error).startswith(name) for name in FAULTS.values())


# ---- replay on the CPU reference ------------------------------------------------
def _scalar_values(program, bits):
    """Scalar bit patterns back to the values cpu_ref.run takes."""
    return [float(np.uint32(b).view(np.float32)) if kind == "f32" else int(b)
            for kind, b in zip(program.scalars, bits)]


def _scalar_bits(program, scalars):
    return [int(np.float32(v).view(np.uint32)) if kind == "f32" else int(v) & 0xFFFFFFFF
            for kind, v in zip(program.scalars, scalars)]


def locate_fault(program, n, scalars, arrays, limit=None):
    """Replay the first `limit` threads on the CPU reference. Returns (fault, threads_checked);
    fault is None when none of them faulted. The inputs are not modified."""
    limit = _setting("SYNBIT_DEBUG_LOCATE_THREADS", DEFAULT_LOCATE_THREADS) if limit is None else limit
    checked = min(n, limit)
    try:
        cpu_ref.run(program, checked, scalars, [np.array(a, np.uint32) for a in arrays])
    except cpu_ref.Fault as fault:
        return fault, checked
    return None, checked


# ---- bundles --------------------------------------------------------------------
def save_bundle(program, n, scalars, arrays, backend, error, directory=None, device=None, launches=None):
    """Write everything needed to replay a faulting run; returns the file name, or None when bundles
    are off (no folder configured) or the inputs exceed SYNBIT_DEBUG_BUNDLE_BYTES."""
    directory = directory or os.environ.get("SYNBIT_DEBUG_DIR")
    if not directory:
        return None
    arrays = [np.ascontiguousarray(a, np.uint32) for a in arrays]
    size = sum(a.nbytes for a in arrays)
    limit = _setting("SYNBIT_DEBUG_BUNDLE_BYTES", DEFAULT_BUNDLE_BYTES)
    if size > limit:
        log.warning("fault bundle skipped: inputs are %d bytes, the limit is %d", size, limit)
        return None
    meta = {"format": BUNDLE_FORMAT, "program": asdict(program), "n": int(n),
            "scalars": _scalar_bits(program, scalars), "backend": backend, "device": device,
            "launches": launches, "error": str(error),
            "python": platform.python_version(), "numpy": np.__version__, "os": platform.platform(),
            "saved": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    code = hashlib.sha256(json.dumps(meta["program"], sort_keys=True).encode()).hexdigest()[:8]
    path = folder / f"fault-{time.time_ns()}-{code}.npz"
    np.savez(path, meta=np.array(json.dumps(meta)), **{f"array{i}": a for i, a in enumerate(arrays)})
    _prune(folder)
    log.warning("fault bundle written: %s", path)
    return str(path)


def _prune(folder):
    keep = _setting("SYNBIT_DEBUG_KEEP", DEFAULT_KEEP)
    for old in sorted(folder.glob("fault-*.npz"), key=lambda p: p.name)[:-keep or None]:
        old.unlink()


def load_bundle(path):
    """-> (program, n, scalars, arrays, meta); scalars are values for cpu_ref.run."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if meta["format"] != BUNDLE_FORMAT:
            raise ValueError(f"unsupported bundle format {meta['format']}")
        arrays = [data[f"array{i}"] for i in range(len(meta["program"]["arrays"]))]
    program = Program(**meta["program"])
    return program, meta["n"], _scalar_values(program, meta["scalars"]), arrays, meta


# ---- hooks used by the runners --------------------------------------------------
def describe_fault(error, program, n, scalars, arrays, backend, device=None, launches=None):
    """Name the thread and instruction of a fault, save a bundle when configured, and log it.
    `backend` labels the executor ("cpu", "gpu:1", ...), `device` is its hardware name and
    `launches` the (first, last) launch number the fault can belong to (None if unknown).
    Returns {"message", "thread", "pc", "bundle", "launches"}; thread and pc are None when the
    replay did not reproduce the fault. Only runs after a fault, never on a good run."""
    message = str(error)
    fault = error if isinstance(error, cpu_ref.Fault) and error.thread is not None else None
    checked = n
    if fault is None:
        fault, checked = locate_fault(program, n, scalars, arrays)
    bundle = save_bundle(program, n, scalars, arrays, backend, message, device=device, launches=launches)
    where = {"message": message, "thread": None, "pc": None, "bundle": bundle, "launches": launches}
    if fault is None:
        log.warning("%s fault not reproduced in the first %d of %d threads (launches %s): %s",
                    backend, checked, n, launches, message)
        return where
    log.warning("%s fault: %s (thread %d, pc %d, launches %s)", backend, message, fault.thread, fault.pc, launches)
    return {**where, "thread": fault.thread, "pc": fault.pc}


def annotate(fault, program, n, scalars, arrays, backend, device=None):
    """A copy of `fault` that says where it happened, for runners that raise Fault. The launch
    range comes from the fault itself (set by the runner that found it)."""
    where = describe_fault(fault, program, n, scalars, arrays, backend, device, fault.launches)
    COUNTERS.add(backend, faults=1)
    text = str(fault) if where["thread"] is None else f"{fault} (thread {where['thread']}, pc {where['pc']})"
    return cpu_ref.Fault(text, where["thread"], where["pc"], where["bundle"], where["launches"])


# ---- command line ---------------------------------------------------------------
def replay(path, trace=None, check_races=False, out=print):
    """Run a bundle on the CPU reference; returns the fault, or None when it ran clean."""
    program, n, scalars, arrays, meta = load_bundle(path)
    out(f"bundle {path}: backend {meta['backend']}, device {meta.get('device')}, "
        f"launches {meta.get('launches')}, n {n}, recorded error: {meta['error']}")
    if trace is not None:
        def step(thread, pc, name, registers):
            out(f"thread {thread} pc {pc:4d} {name:10s} r={[hex(v) for v in registers[:program.n_regs]]}")
        steps = {"threads": [trace], "on_step": step}
    else:
        steps = {}
    try:
        cpu_ref.run(program, n, scalars, [a.copy() for a in arrays], **steps)
    except cpu_ref.Fault as fault:
        out(f"reproduced on the CPU reference: {fault} (thread {fault.thread}, pc {fault.pc})")
        return fault
    out("the CPU reference ran without a fault" + ("" if trace is None else f" in thread {trace}"))
    if check_races:
        for c in races.check(program, n, scalars, arrays):
            out(f"conflict at array {c.slot}[{c.index}]: thread {c.first.thread} {c.first.op} "
                f"vs thread {c.second.thread} {c.second.op}")
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m synbit.diagnostics")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("replay", help="replay a fault bundle on the CPU reference")
    one.add_argument("file")
    one.add_argument("--trace", type=int, metavar="THREAD", help="print every instruction of one thread")
    one.add_argument("--races", action="store_true", help="when no fault is reproduced, look for data races")
    args = parser.parse_args(argv)
    replay(args.file, args.trace, args.races)


if __name__ == "__main__":
    main()
