"""CPU runs compiled by Intel's ISPC: 8 threads per core at once, many times the interpreter.

Used by rust_core.run(backend="cpu") when it can give the very same result, otherwise the
Rust interpreter runs as before:

  * the program's threads are independent and its jumps form ordinary ifs and loops
    (no shared memory, no barriers);
  * ISPC and a linker are found, the CPU has AVX2, and there are at least MIN_THREADS
    threads (compiling takes a few tenths of a second, once per program and machine).

Bounds checks and the jump budget stay, floats are IEEE without fused multiply-add. On any
fault the written arrays are restored and the interpreter runs the program again, so the
message and the partial data are the ordinary ones.

ISPC is looked up in SYNBIT_ISPC, on PATH, then in <data dir>/ispc (get it from
github.com/ispc/ispc/releases). The linker is SYNBIT_LINKER, or on Windows lld-link or the
rust-lld of the Rust toolchain, elsewhere cc or ld. SYNBIT_CPU_ISPC=0 turns this off.
Compiled kernels are kept in SYNBIT_CACHE_DIR (default <data dir>/cpu). status() tells
whether ISPC is in use and why not.
"""
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings

import numpy as np

from . import ispc_translate
from .isa import ATOMICS, NAMES, WRITES, grouped, unpack, verify

MIN_THREADS = 1024
MAX_WORDS = 1 << 29  # ISPC addresses array elements by a signed 32-bit byte offset
ALONE_SECONDS = 0.002  # about what starting one thread per core costs
TARGET = ispc_translate.WIDTHS["ispc8"]  # 16 lanes on AVX2 were never faster
stats = {"ran": 0, "faulted": 0}
_lock = threading.Lock()
_kernels = {}  # program -> entry point, or None when it has to be interpreted
_tools = {}


def independent(p):
    """The rule of rust/src/cpu.rs: threads may run in any order, or at once."""
    written = {(w >> 16) & 255 for w in p.code if NAMES[w & 255] in WRITES}
    keeps = ("NOP", "STORE", "JMP", "JZ", "RET", "SSTORE", "BARRIER", *ATOMICS)
    index_is_thread = all((w >> 8) & 255 or NAMES[w & 255] in keeps for w in p.code)
    for word in p.code:
        op, _, slot, index = unpack(word)
        if NAMES[op] in ("LOAD", *WRITES) and slot in written and (index != 0 or not index_is_thread):
            return False
    return True


def data_dir():
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "synbit"


def _has_avx2():
    if platform.machine().lower() not in ("amd64", "x86_64"):
        return False
    if os.name == "nt":
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))  # PF_AVX2_INSTRUCTIONS_AVAILABLE
    try:
        with open("/proc/cpuinfo") as f:
            return any("avx2" in line.split() for line in f if line.startswith("flags"))
    except OSError:
        return False


def _default_floats():
    """As in cpu.rs: a caller that flushes to zero or rounds another way is interpreted."""
    tiny, half, one = np.float32(np.finfo(np.float32).tiny), np.float32(0.5), np.float32(1.0)
    with np.errstate(all="ignore"):
        small = tiny * half
        return bool(small != 0 and small * np.float32(2.0) == tiny and one + tiny == one
                    and -one - tiny == -one and one - tiny == one)


def _find_ispc():
    named = os.environ.get("SYNBIT_ISPC")
    if named:
        return shutil.which(named)
    local = data_dir() / "ispc" / ("ispc.exe" if os.name == "nt" else "ispc")
    return shutil.which("ispc") or shutil.which(str(local))


def _find_linker():
    """A function giving the commands that link one object into a library without a C runtime."""
    named = os.environ.get("SYNBIT_LINKER")
    if os.name == "nt":
        found = shutil.which(named or "lld-link") or (None if named else shutil.which("rust-lld"))
        if not found and not named:
            toolchains = Path(os.environ.get("RUSTUP_HOME") or Path.home() / ".rustup") / "toolchains"
            found = next(map(str, sorted(toolchains.glob("*/lib/rustlib/*/bin/rust-lld.exe"))), None)
        if not found:
            return None
        flavor = ["-flavor", "link"] if Path(found).stem.lower() == "rust-lld" else []

        def commands(obj, library):
            # ISPC calls memset and friends for some programs. Windows itself has them in
            # ntdll.dll, and the linker can write the import library that says so.
            names = os.path.join(os.path.dirname(obj), "ntdll")
            with open(names + ".def", "w") as f:
                f.write("LIBRARY ntdll.dll\nEXPORTS\n__chkstk\nmemcpy\nmemmove\nmemset\n")
            return [[found, *flavor, "-lib", f"-def:{names}.def", "-machine:x64", f"-out:{names}.lib"],
                    [found, *flavor, "-dll", "-noentry", f"-out:{library}", obj, names + ".lib"]]

        return commands
    found = shutil.which(named) if named else shutil.which("cc") or shutil.which("ld")
    if not found:
        return None
    extra = [] if Path(found).name.endswith("ld") else ["-nostdlib"]
    return lambda obj, library: [[found, "-shared", *extra, obj, "-o", library]]


def _setup():
    """(ispc, linker, None) or (None, None, why not); looked up once per setting."""
    settings = tuple(os.environ.get(k) for k in ("SYNBIT_ISPC", "SYNBIT_LINKER", "SYNBIT_CPU_ISPC"))
    if settings not in _tools:
        ispc = linker = why = None
        if settings[2] == "0":
            why = "turned off by SYNBIT_CPU_ISPC=0"
        elif sys.platform == "darwin" or not _has_avx2():
            why = "needs an x86-64 CPU with AVX2 under Windows or Linux"
        else:
            ispc, linker = _find_ispc(), _find_linker()
            if not ispc:
                why = "ISPC not found"
            elif not linker:
                why = "no linker found"
        _tools[settings] = (ispc, linker, None) if why is None else (None, None, why)
    return _tools[settings]


def status():
    """Where CPU runs are compiled from, or the reason they are interpreted."""
    ispc, _, why = _setup()
    return why or ispc


def _compile(source, ispc, linker):
    """The kernel of `source` from the disk cache, built first if it is not there."""
    stamp = os.stat(ispc)
    identity = "\0".join([source, *ispc_translate.FLAGS, TARGET, ispc, str(stamp.st_size), str(stamp.st_mtime_ns)])
    cache = Path(os.environ.get("SYNBIT_CACHE_DIR") or data_dir() / "cpu").absolute()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    library = cache / (hashlib.sha256(identity.encode()).hexdigest() + (".dll" if os.name == "nt" else ".so"))
    if library.is_file():
        try:
            return ctypes.CDLL(str(library))
        except OSError:
            library.unlink(missing_ok=True)  # damaged: build it again
    # Built aside and moved in place, so other processes never see half a file.
    with tempfile.TemporaryDirectory(dir=cache, ignore_cleanup_errors=True) as work:
        text, obj, built = (os.path.join(work, name) for name in ("k.ispc", "k.o", library.name))
        with open(text, "w") as f:
            # The Microsoft ABI wants this symbol from any code using floats; there is no C
            # runtime to give it.
            f.write(source + ("\nuniform int32 _fltused = 0;\n" if os.name == "nt" else ""))
        position = ["--dllexport"] if os.name == "nt" else ["--pic"]
        for command in ([ispc, *ispc_translate.FLAGS, *position, f"--target={TARGET}", text, "-o", obj],
                        *linker(obj, built)):
            done = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=300)
            if done.returncode:
                raise OSError(f"{Path(command[0]).name} failed: {(done.stderr or done.stdout)[-500:]}")
        try:
            os.replace(built, library)
        except OSError:
            if not library.is_file():  # else another process got there first
                raise
    return ctypes.CDLL(str(library))


def _kernel(p, ispc, linker):
    key = (ispc, tuple(p.code), tuple(p.consts), p.n_regs, tuple(p.scalars), tuple(p.arrays), p.returns,
           p.budget, tuple(p.shared))
    with _lock:
        if key not in _kernels:
            entry = None
            try:
                verify(p)
                if not grouped(p) and independent(p) and all(0 <= c <= 0xFFFFFFFF for c in p.consts):
                    entry = _compile(ispc_translate.translate(p), ispc, linker).span
                    entry.restype = ctypes.c_int
                    entry.argtypes = [ctypes.c_uint32, ctypes.c_uint32, *[ctypes.c_void_p] * 4]
            except (ispc_translate.Unstructured, RecursionError):
                pass  # jumps that do not nest
            except ValueError:
                pass  # not a valid program: the interpreter reports why
            except (OSError, subprocess.TimeoutExpired) as e:
                warnings.warn(f"SynBit could not compile for the CPU, interpreting instead: {e}", RuntimeWarning)
            _kernels[key] = entry
        return _kernels[key]


def _workers():
    """The interpreter's setting; None for a value it rejects, so that it gets to say so."""
    text = os.environ.get("SYNBIT_CPU_THREADS")
    if not text:
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:
            return os.cpu_count() or 1
    text = text.strip()
    return int(text) if text.isascii() and text.isdigit() and int(text) > 0 else None


def _each(starts, work, workers):
    """work(first) for every chunk: on this thread, joined by others if the run takes long.

    Starting threads costs more than a small run, and none are left behind afterwards.
    """
    pending = iter(starts)  # shared: next() of a range iterator is one step in CPython
    errors = []

    def drain(until=None):
        for first in pending:
            work(first)
            if until is not None and time.perf_counter() > until:
                return

    def helper():
        try:
            drain()
        except BaseException as error:  # carried to the caller, which raises it
            errors.append(error)

    drain(time.perf_counter() + ALONE_SECONDS if workers > 1 else None)
    left = pending.__length_hint__()
    helpers = [threading.Thread(target=helper, name="synbit-cpu") for _ in range(min(workers - 1, left - 1))]
    for thread in helpers:
        thread.start()
    try:
        drain()
    finally:
        for thread in helpers:
            thread.join()
    if errors:
        raise errors[0]


def try_run(p, n, scalars, arrays):
    """Return values of n threads, or None when the interpreter has to do the run.

    `scalars` are 32-bit patterns, `arrays` distinct contiguous uint32 arrays (rust_core sees
    to both). None leaves the arrays as they were.
    """
    if not MIN_THREADS <= n <= 0x7FFF0000 or any(a.size > MAX_WORDS for a in arrays):
        return None
    ispc, linker, why = _setup()
    workers = _workers()
    if why or workers is None or not _default_floats():
        return None
    entry = _kernel(p, ispc, linker)
    if entry is None:
        return None
    words = np.array(scalars, np.uint32)
    lengths = np.array([a.size for a in arrays], np.uint32)
    pointers = (ctypes.c_void_p * max(1, len(arrays)))(*[a.ctypes.data for a in arrays])
    out = np.zeros(n, np.uint32)
    written = sorted({(w >> 16) & 255 for w in p.code if NAMES[w & 255] in WRITES})
    saved = [arrays[slot].copy() for slot in written]
    failed = threading.Event()
    chunk = (n // (workers * 64) + 8) & ~7

    def span(first):
        if not failed.is_set() and entry(first, min(n, first + chunk), words.ctypes.data, pointers,
                                         lengths.ctypes.data, out.ctypes.data):
            failed.set()

    _each(range(0, n, chunk), span, workers)
    if failed.is_set():
        for slot, before in zip(written, saved):
            arrays[slot][:] = before
        stats["faulted"] += 1
        return None
    stats["ran"] += 1
    return out
