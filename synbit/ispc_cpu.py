"""CPU runs compiled by Intel's ISPC: several threads per core at once, many times the interpreter.

Used by rust_core.run(backend="cpu") when it can give the very same result, otherwise the
Rust interpreter runs as before:

  * the program's threads are independent and its jumps form ordinary ifs and loops
    (no shared memory, no barriers);
  * the CPU has AVX2 (x86-64) or is 64-bit ARM under Linux, a linker is found, and there are
    at least MIN_THREADS threads (compiling takes a few tenths of a second, once per program
    and machine).

Bounds checks and the jump budget stay, floats are IEEE without fused multiply-add. On any
fault the written arrays are restored and the interpreter runs the program again, so the
message and the partial data are the ordinary ones.

ISPC is looked up in SYNBIT_ISPC, on PATH, then in <data dir>/ispc; the first run that needs
it and finds none downloads it (ispc_setup.py). The linker is SYNBIT_LINKER, or on Windows
lld-link or the rust-lld of the Rust toolchain, elsewhere cc or ld. SYNBIT_CPU_ISPC=0 turns
all of this off.
Compiled kernels are kept in SYNBIT_CACHE_DIR (default <data dir>/cpu). status() tells
whether ISPC is in use and why not.
"""
from collections import namedtuple
import ctypes
import functools
import hashlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import _thread
import threading
import time
import warnings

import numpy as np

from . import isa, ispc_setup, ispc_translate
from .isa import ATOMICS, NAMES, WRITES, grouped, unpack, verify

MIN_THREADS = 1024
MAX_WORDS = 1 << 29  # ISPC addresses array elements by a signed 32-bit byte offset
ALONE_SECONDS = 0.002  # about what starting one thread per core costs
# Pieces a run is cut into, and how big a piece of a fast run grows (results/ispc_vs_rust.md):
# 64 per worker made spectral-norm 1.5x slower, 4 made fannkuch, whose pieces are slow, 9% slower.
CHUNKS_PER_WORKER = 16
MIN_CHUNKS_PER_WORKER = 4
PIECE_SECONDS = 0.0002
# Handing out the pieces of a long run is done by native code (DRAIN): taking a piece costs a few
# nanoseconds instead of about 6 microseconds of Python and ctypes, so pieces can be much smaller.
# False = the older way, one Python call per piece (kept to measure against).
NATIVE_DRAIN = True
DRAIN_CHUNKS_PER_WORKER = 64
# Next piece number and a fault flag are shared by the workers; `next` counts from 0.
DRAIN = """
export uniform int32 drain(uniform int32 * uniform shared, uniform u32 first, uniform u32 end, uniform u32 piece,
    const uniform u32 * uniform s, uniform u32 * uniform * uniform mem, const uniform u32 * uniform len,
    uniform u32 * uniform out) {
  uniform int32 fault = 0;
  while (fault == 0 && atomic_add_global(&shared[1], 0) == 0) {
    uniform int64 lo = (uniform int64)first + (uniform int64)atomic_add_global(&shared[0], 1) * piece;
    if (lo >= end) break;
    uniform int64 hi = min(lo + piece, (uniform int64)end);
    fault = span((u32)lo, (u32)hi, s, mem, len, out);
  }
  if (fault != 0) atomic_add_global(&shared[1], 1);
  return fault;
}
"""
NO_ISPC = "ISPC not found"
stats = {"ran": 0, "faulted": 0}
Kernel = namedtuple("Kernel", "span drain")
_lock = threading.Lock()
_kernels = {}  # program -> entry point, or None when it has to be interpreted
_tools = {}
_fetch_lock = threading.Lock()
_fetched = set()  # settings a download was tried for: once per process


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
    placed = ispc_setup.data_dir() / "ispc" / ispc_setup.EXECUTABLE  # put there by hand
    downloaded = ispc_setup.default_directory() / "bin" / ispc_setup.EXECUTABLE
    return shutil.which("ispc") or shutil.which(str(placed)) or shutil.which(str(downloaded))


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


def _look_up(off):
    if off:
        return None, None, "turned off by SYNBIT_CPU_ISPC=0"
    if ispc_setup.machine() is None:
        return None, None, "needs x86-64 with AVX2 (Windows or Linux) or 64-bit ARM (Linux)"
    linker = _find_linker()
    if not linker:
        return None, None, "no linker found"
    ispc = _find_ispc()
    if not ispc:
        return None, None, NO_ISPC
    return ispc, linker, None


def _setup(fetch=False):
    """(ispc, linker, None) or (None, None, why not); looked up once per setting.

    `fetch`: download ISPC when it is all that is missing."""
    settings = tuple(os.environ.get(k) for k in ("SYNBIT_ISPC", "SYNBIT_LINKER", "SYNBIT_CPU_ISPC"))
    if settings not in _tools:
        _tools[settings] = _look_up(settings[2] == "0")
    if fetch and _tools[settings][2] == NO_ISPC and ispc_setup.automatic():
        with _fetch_lock:  # other callers wait for the one that downloads
            if settings not in _fetched:
                _fetched.add(settings)
                log = logging.getLogger(__name__)
                log.warning("SynBit: downloading ISPC %s once, for faster CPU runs "
                            "(SYNBIT_ISPC_DOWNLOAD=0 to skip)", ispc_setup.VERSION)
                try:
                    ispc_setup.install()
                except OSError as e:
                    warnings.warn(f"SynBit could not download ISPC, interpreting instead: {e}", RuntimeWarning)
                _tools[settings] = _look_up(False)
    return _tools[settings]


def status():
    """Where CPU runs are compiled from, or the reason they are interpreted."""
    ispc, _, why = _setup()
    return why or ispc


@functools.cache
def _translator_digest():
    """Of the code that turns a program into ISPC, so that changing it leaves the cache behind."""
    return hashlib.sha256(b"".join(Path(m.__file__).read_bytes() for m in (ispc_translate, isa))).hexdigest()


def _compile(p, program, ispc, linker):
    """The kernel of `p` (`program`: all that is in it) from the disk cache, built first if it is not there.

    Translating takes tens of ms, so the cache is keyed by the program, not by the ISPC text.
    """
    stamp = os.stat(ispc)
    target, oldest = ispc_translate.TARGETS[ispc_setup.machine()]
    flags = [*ispc_translate.FLAGS, f"--cpu={oldest}", f"--target={target}"]
    identity = "\0".join([repr(program), _translator_digest(), DRAIN, *flags, ispc,
                          str(stamp.st_size), str(stamp.st_mtime_ns)])
    cache = Path(os.environ.get("SYNBIT_CACHE_DIR") or ispc_setup.data_dir() / "cpu").absolute()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    library = cache / (hashlib.sha256(identity.encode()).hexdigest() + (".dll" if os.name == "nt" else ".so"))
    if library.is_file():
        try:
            return ctypes.CDLL(str(library))
        except OSError:
            library.unlink(missing_ok=True)  # damaged: build it again
    source = ispc_translate.translate(p) + DRAIN
    # Built aside and moved in place, so other processes never see half a file.
    with tempfile.TemporaryDirectory(dir=cache, ignore_cleanup_errors=True) as work:
        text, obj, built = (os.path.join(work, name) for name in ("k.ispc", "k.o", library.name))
        with open(text, "w") as f:
            # The Microsoft ABI wants this symbol from any code using floats; there is no C
            # runtime to give it.
            f.write(source + ("\nuniform int32 _fltused = 0;\n" if os.name == "nt" else ""))
        position = ["--dllexport"] if os.name == "nt" else ["--pic"]
        for command in ([ispc, *flags, *position, text, "-o", obj], *linker(obj, built)):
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
    program = (tuple(p.code), tuple(p.consts), p.n_regs, tuple(p.scalars), tuple(p.arrays), p.returns,
               p.budget, tuple(p.shared))
    key = (ispc, *program)
    with _lock:
        if key not in _kernels:
            entry = None
            try:
                verify(p)
                if not grouped(p) and independent(p) and all(0 <= c <= 0xFFFFFFFF for c in p.consts):
                    library = _compile(p, program, ispc, linker)
                    span, drain = library.span, library.drain
                    span.restype = drain.restype = ctypes.c_int
                    span.argtypes = [ctypes.c_uint32, ctypes.c_uint32, *[ctypes.c_void_p] * 4]
                    drain.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                                      *[ctypes.c_void_p] * 4]
                    entry = Kernel(span, drain)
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


def _whole_gangs(threads):
    """Up to a whole number of gangs of 8."""
    return (threads + 8) & ~7


def _each(n, span, workers, native=None):
    """span(first, end) over 0..n in pieces: on this thread, joined by others if the run takes long.

    `native(counters, first, end, piece)`, if given, does what the others' span calls would: run
    pieces of `piece` threads from first to end until none is left, pieces being taken one at a
    time from `counters` (shared by the workers).

    Starting threads and handing out a piece both cost time: a short run stays on this thread,
    and the pieces of a fast one are made bigger. No threads are left behind.
    """
    small = _whole_gangs(n // (workers * CHUNKS_PER_WORKER))
    # A piece costs microseconds of Python however few threads it holds, so while the run looks
    # cheap this thread takes twice as many at a time (never more than a late slow part can bear).
    most = max(small, MIN_THREADS, _whole_gangs(n // (workers * MIN_CHUNKS_PER_WORKER)))
    step = small
    done, spent, begin = 0, 0.0, time.perf_counter()
    while done < n:
        span(done, min(n, done + step))
        done = min(n, done + step)
        spent = time.perf_counter() - begin
        if spent < ALONE_SECONDS / 10:
            step = min(2 * step, most)
        # Others are worth starting once the rest looks long. The first pieces can be the
        # cheap ones, so after ALONE_SECONDS they are started whatever it looks like.
        long_left = spent > ALONE_SECONDS / 10 and spent * (n - done) > ALONE_SECONDS * done
        if workers > 1 and (long_left or spent > ALONE_SECONDS):
            break
    if done >= n:
        return
    # For the same reason never so big that there is nothing left to even out between cores.
    fitting = _whole_gangs(int(done * PIECE_SECONDS / spent))
    chunk = max(small, min(fitting, _whole_gangs(n // (workers * MIN_CHUNKS_PER_WORKER))))
    if native is not None and NATIVE_DRAIN:
        # Native code takes the pieces one after the other from a shared counter, so a piece costs
        # almost nothing and can be small; only a handful of ctypes calls are left.
        piece = max(8, _whole_gangs((n - done) // (workers * DRAIN_CHUNKS_PER_WORKER)))
        shared = np.zeros(2, np.int32)  # next piece number, fault seen
        first, end = done, n
        pieces = -(-(end - first) // piece)

        def drain():
            native(shared.ctypes.data, first, end, piece)

        workers = min(workers, pieces)
    else:
        # Shared: next() of a range iterator is one step in CPython.
        pending = iter(range(done, n, chunk))

        def drain():
            for first in pending:
                span(first, min(n, first + chunk))

        workers = min(workers, pending.__length_hint__())
    errors = []

    def helper(finished):
        try:
            drain()
        except BaseException as error:  # carried to the caller, which raises it
            errors.append(error)
        finally:
            finished.release()

    waiting = []
    try:
        for _ in range(workers - 1):
            # Bare threads: starting one costs a fraction of threading.Thread, which waits
            # for the new thread to say it began. The lock is released as the last step.
            finished = _thread.allocate_lock()
            finished.acquire()
            waiting.append(finished)
            _thread.start_new_thread(helper, (finished,))
        drain()
    finally:
        for finished in waiting:
            finished.acquire()
    if errors:
        raise errors[0]


def try_run(p, n, scalars, arrays):
    """Return values of n threads, or None when the interpreter has to do the run.

    `scalars` are 32-bit patterns, `arrays` distinct contiguous uint32 arrays (rust_core sees
    to both). None leaves the arrays as they were.
    """
    # The same signed byte offset limit applies to the output array.
    if not MIN_THREADS <= n <= MAX_WORDS or any(a.size > MAX_WORDS for a in arrays):
        return None
    ispc, linker, why = _setup(fetch=True)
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

    # Looked up once: asking NumPy for an address takes longer than a small piece does.
    s, sizes, results = words.ctypes.data, lengths.ctypes.data, out.ctypes.data

    def span(first, end):
        if not failed.is_set() and entry.span(first, end, s, pointers, sizes, results):
            failed.set()

    def native(counters, first, end, piece):
        if entry.drain(counters, first, end, piece, s, pointers, sizes, results):
            failed.set()

    _each(n, span, workers, native)
    if failed.is_set():
        for slot, before in zip(written, saved):
            arrays[slot][:] = before
        stats["faulted"] += 1
        return None
    stats["ran"] += 1
    return out
