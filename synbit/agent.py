"""AI-facing layer: one call compiles, runs and verifies; data lives behind handles.

Handles are immutable, content-addressed arrays, so a "snapshot" is just a list of
handles and forking it costs nothing. Every result is small (handles, stats, a few
values) so a model never has to read bulk data. See docs/AGENT_SPEC.md.

Run `python -m synbit.agent` for a JSON-lines session (one request per line).
"""
import ast
from concurrent.futures import ThreadPoolExecutor
import functools
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import textwrap
import threading
import time
from dataclasses import asdict, dataclass

import numpy as np

from . import card_summary, diagnostics, rust_core
from .cpu_ref import Fault
from .backends import Runner
from .cuda import CudaError, Gpu
from .desugar import kernel_of
from .isa import NAMES, WRITES, unpack
from .naming import name_array

BACKENDS = ("cpu", "gpu", "vulkan")
DTYPES = {"i32": np.int32, "u32": np.uint32, "f32": np.float32}
ARRAY_TYPES = {"i32s": "i32", "u32s": "u32", "f32s": "f32"}
REDUCERS = {      # the lines that fold {y} into {x}
    "add": ("{x} = {x} + {y}",),
    "min": ("if {y} < {x}:", "    {x} = {y}"),
    "max": ("if {y} > {x}:", "    {x} = {y}"),
}
REDUCE_LEVELS = 3      # levels of the pairwise tree one launch folds: 2**3 values per thread


def _fold_lines(fn, x, y, depth):
    return ["    " * depth + line.format(x=x, y=y) for line in REDUCERS[fn]]


def pairwise_fold(fn, leaf, inside, levels=REDUCE_LEVELS):
    """Kernel lines that fold values j .. j + 2**levels - 1 as levels of the pairwise tree.

    `leaf(i)` gives (lines, name) computing value i and `inside(i)` the condition that it
    exists; value 0 always does. Returns (lines indented for a function body, result name).
    A level-by-level tree carries an odd last element up, and so does this, so the bits of a
    reduction do not depend on how many levels one launch takes.
    """
    lines = []

    def node(first, level, depth):      # leaves the fold of the values from `first` in acc<level>
        pad = "    " * depth
        if level == 0:
            code, value = leaf(first)
            lines.extend(pad + line for line in code)
            lines.append(f"{pad}acc0 = {value}")
            return
        half = 1 << (level - 1)
        left, right = f"acc{level}", f"acc{level - 1}"
        node(first, level - 1, depth)
        lines.append(f"{pad}{left} = {right}")
        lines.append(f"{pad}if {inside(first + half)}:")
        node(first + half, level - 1, depth + 1)
        lines.extend(_fold_lines(fn, left, right, depth + 1))

    node(0, levels, 1)
    return lines, f"acc{levels}"


def _reduce_kernel(fn, dtype, levels=REDUCE_LEVELS):
    lines, result = pairwise_fold(fn, lambda i: ([], f"a[j + {i}]"), lambda i: f"j + {i} < len(a)", levels)
    return "\n".join([f"def red(t: index, a: {dtype}s) -> {dtype}:", f"    j = t * {1 << levels}",
                      *lines, f"    return {result}\n"])


@dataclass(frozen=True)
class _Remote:
    """An array whose words are not in host memory: on the card `dev`, or, with dev None, all
    zeros that exist nowhere yet."""

    dtype: str
    size: int
    dev: object = None

    @property
    def nbytes(self):
        return 4 * self.size


@functools.lru_cache(maxsize=256)
def _compiled_meta(source):
    """(program, parameter kinds, hash, written slots) of a source text."""
    program = rust_core.compile_source(source)
    return program, _param_kinds(source), _program_hash(program), frozenset(_written_slots(program))


def _compiled(source):
    """(program, parameter kinds) of a source text. Translating takes milliseconds and the array
    layers send the same few kernels on every call; a source that fails is not remembered."""
    return _compiled_meta(source)[:2]


def _derived_handle(recipe, slot):
    """Handle of a result left on the card. Its words are not here to hash, so the name comes
    from the call that made them (program, inputs, scalars) and which of its arrays it is."""
    return "k" + hashlib.sha256(repr((recipe, slot)).encode()).hexdigest()[:12]


class Failure(Exception):
    """A request failed at `stage`; the message is short and meant for a model."""

    def __init__(self, stage, err, line=None, details=None):
        super().__init__(err)
        self.stage, self.err, self.line, self.details = stage, err, line, details or {}

    def as_dict(self):
        out = {"ok": False, "stage": self.stage, "err": self.err}
        if self.line is not None:
            out["line"] = self.line
        return {**out, **self.details}


def _plain(value):
    """JSON-safe number: non-finite floats become strings."""
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else str(value)
    return int(value)


def _view(bits, dtype):
    return bits.view(DTYPES[dtype])


class Session:
    """Handles stay readable until free() or close(); temporaries of scan/reduce are dropped.

    A handle names the content of its array, except for results left on the card (see run),
    whose handle names the call that computed them.

    ram_bytes: arrays kept in RAM; beyond it the ones read longest ago move to a temporary
    file and come back on the next read (None keeps everything in RAM).
    resident_bytes: device copies and spare device buffers; the cap also shrinks to
    device_share of the memory the driver reports free, so other programs keep room.
    """

    def __init__(self, workers=4, resident_bytes=1 << 30, verify_threads=512,
                 ram_bytes=None, spill_dir=None, device_share=0.5, device=0):
        if isinstance(device, bool) or not isinstance(device, int) or device < 0:
            raise Failure("request", "device must be a non-negative integer")
        self.workers = workers
        self.verify_threads = verify_threads
        self.resident_bytes = resident_bytes
        self.ram_bytes = ram_bytes
        self.device_share = device_share
        self.device = device
        self._spill_root = spill_dir   # parent of the session's own temporary folder
        self._spill = None             # that folder, made on the first spill
        self._device = None     # _Device, created on the first backend="gpu" call
        self._vulkan = None     # _VulkanDevice, created on the first backend="vulkan" call
        self._runners = {}      # (program hash, fast) -> Runner (PTX loaded once)
        self._values = {}       # handle -> (read-only uint32 bits, dtype), read longest ago first
        self._ram = 0           # bytes in _values
        self._files = {}        # handle -> (path, dtype): copy on disk, kept until freed
        self._remote = {}       # handle -> _Remote: not downloaded (or not yet made)
        self._public = set()    # handles a caller has seen; the rest are temporaries
        self._cache = {}        # run or op key -> result
        self._verified = set()  # (program, backend, inputs, scalars, threads) already matched the CPU
        self._refs = {}         # handle -> keys in _cache/_verified that name it
        self._lock = threading.Lock()
        self._chain_lock = threading.Lock()  # one scan/reduce at a time drops temporaries
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        if not getattr(self, "_closed", True):
            self.close()

    def close(self):
        """Give back every array, device buffer and temporary file. Safe to call twice."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            runners, self._runners = list(self._runners.values()), {}
            self._values, self._files, self._remote, self._ram = {}, {}, {}, 0
            self._public, self._cache, self._verified, self._refs = set(), {}, set(), {}
            spill, self._spill = self._spill, None
        if self._device is not None:
            with self._device.lock:
                self._device.bind()
                for runner in runners:
                    runner.close()
                self._device.close()
        if self._vulkan is not None:
            self._vulkan.close()
        if spill is not None:
            shutil.rmtree(spill)

    def _live(self):
        if self._closed:
            raise Failure("request", "session is closed")

    # ---- handles -------------------------------------------------------
    def put(self, values, dtype="i32"):
        if dtype not in DTYPES:
            raise Failure("request", f"dtype must be one of {sorted(DTYPES)}")
        try:
            bits = np.ascontiguousarray(np.asarray(values, dtype=DTYPES[dtype])).ravel().view(np.uint32)
        except (TypeError, ValueError, OverflowError) as e:
            raise Failure("request", f"bad values: {e}")
        return self._store(bits, dtype)

    def _store(self, bits, dtype, public=True, copy=True):
        """copy=False: `bits` is a fresh array nothing else writes (a kernel result)."""
        self._live()
        bits, digest = name_array(dtype, np.asarray(bits, dtype=np.uint32), copy)
        handle = "b" + digest[:12]
        bits.setflags(write=False)
        with self._lock:
            if not self._known(handle):
                self._keep(handle, bits, dtype)
            if public:
                self._public.add(handle)
        return {"h": handle, "n": int(bits.size)}

    def blank(self, n, dtype="i32"):
        """An n-element array of zeros that takes no memory until a kernel or a reader needs it:
        the cheap way to give a kernel an output array."""
        if dtype not in DTYPES:
            raise Failure("request", f"dtype must be one of {sorted(DTYPES)}")
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise Failure("request", "n must be a non-negative integer")
        self._live()
        handle = f"z{dtype}{n}"
        with self._lock:
            if not self._known(handle):
                self._remote[handle] = _Remote(dtype, n)
            self._public.add(handle)
        return {"h": handle, "n": n}

    def _known(self, handle):
        return handle in self._values or handle in self._files or handle in self._remote

    def _unchanged(self, handle, bits, dtype, public):
        """The handle of an array the kernel only read: same content, so nothing to copy or hash."""
        with self._lock:
            if not isinstance(bits, _Remote) and not self._known(handle):   # freed meanwhile
                self._keep(handle, bits, dtype)
            if public:
                self._public.add(handle)
        return handle

    def _leave_on_card(self, dev, handle, buf, dtype, size):
        """Called under dev.lock: a result buffer becomes the only copy of `handle`."""
        with self._lock:
            if self._known(handle):
                dev.give(buf, 4 * size)
                return
            self._remote[handle] = _Remote(dtype, size, dev)
        dev.adopt(handle, buf, 4 * size)

    def _fetch(self, handle):
        """Bring the words of a remote array into host memory (no-op for any other handle)."""
        with self._lock:
            remote = self._remote.get(handle)
        if remote is None:
            return
        if remote.dev is None:
            self._arrived(handle, remote, np.zeros(remote.size, np.uint32))
            return
        with remote.dev.lock:
            with self._lock:
                if self._remote.get(handle) is not remote:    # fetched or freed meanwhile
                    return
            self._arrived(handle, remote, remote.dev.read(handle, remote.size))

    def _arrived(self, handle, remote, bits):
        bits.setflags(write=False)
        with self._lock:
            if self._remote.get(handle) is remote:
                del self._remote[handle]
                self._keep(handle, bits, remote.dtype)

    def _keep(self, handle, bits, dtype):
        """Put an array in RAM as the most recently read; spill the oldest beyond ram_bytes."""
        self._values[handle] = (bits, dtype)
        self._ram += bits.nbytes
        if self.ram_bytes is None:
            return
        for old in list(self._values):
            if self._ram <= self.ram_bytes or old == handle:
                break
            old_bits, old_dtype = self._values.pop(old)
            self._ram -= old_bits.nbytes
            if old not in self._files:
                if self._spill is None:
                    self._spill = tempfile.mkdtemp(prefix="synbit-", dir=self._spill_root)
                path = os.path.join(self._spill, old + ".bin")
                old_bits.tofile(path)
                self._files[old] = (path, old_dtype)

    def _array(self, handle, dtype=None):
        self._live()
        self._fetch(handle)
        with self._lock:
            found = self._values.pop(handle, None)
            if found is not None:
                self._values[handle] = found   # most recently read goes last
            elif handle in self._files:
                path, held = self._files[handle]
                bits = np.fromfile(path, dtype=np.uint32)
                bits.setflags(write=False)
                found = (bits, held)
                self._keep(handle, bits, held)
        if found is None:
            raise Failure("request", f"unknown handle {handle!r}")
        if dtype is not None and found[1] != dtype:
            raise Failure("request", f"handle {handle} holds {found[1]}, parameter wants {dtype}")
        return found

    def free(self, handles):
        """Forget handles: their arrays, device copies, files and the cached results naming them."""
        if isinstance(handles, str) or not all(isinstance(h, str) for h in handles):
            raise Failure("request", "free needs a list of handles")
        with self._lock:
            known = [h for h in handles if self._known(h)]
            self._public.difference_update(known)
        self._drop(known)
        return {"freed": len(known)}

    def _drop(self, handles):
        files = []
        with self._lock:
            for h in handles:
                found = self._values.pop(h, None)
                if found is not None:
                    self._ram -= found[0].nbytes
                if h in self._files:
                    files.append(self._files.pop(h)[0])
                self._remote.pop(h, None)     # freed: nothing to download
                for key in self._refs.pop(h, ()):
                    self._cache.pop(key, None)
                    self._verified.discard(key)
        for dev in (self._device, self._vulkan):
            if dev is not None:
                dev.forget(handles)
        for path in files:
            os.remove(path)

    def _index(self, key, refs):
        """Called under the lock: note every handle a cache key names, so free() can find it."""
        for h in refs:
            self._refs.setdefault(h, set()).add(key)

    def usage(self):
        """Bytes held now, so a caller can pick ram_bytes and resident_bytes from real load."""
        with self._lock:
            out = {"ram": self._ram, "values": len(self._values), "files": len(self._files),
                   "remote": len(self._remote),
                   "disk": sum(os.path.getsize(p) for p, _ in self._files.values()),
                   "cached": len(self._cache), "verified": len(self._verified)}
        for name, dev in (("gpu", self._device), ("vulkan", self._vulkan)):
            if dev is not None:
                out[name] = dev.usage()
        return out

    def get(self, handle, start=0, count=8):
        bits, dtype = self._array(handle)
        return {"values": [_plain(v) for v in _view(bits, dtype)[start:start + count]], "n": int(bits.size)}

    def read(self, handle):
        """All values of a handle as a read-only NumPy array of its own dtype."""
        bits, dtype = self._array(handle)
        return _view(bits, dtype)

    def stats(self, handle):
        bits, dtype = self._array(handle)
        return _stats(_view(bits, dtype))

    # ---- compile -------------------------------------------------------
    def _compile_meta(self, source):
        try:
            return _compiled_meta(source)
        except SyntaxError as e:
            raise Failure("parse", e.msg, e.lineno)
        except rust_core.RustError as e:
            msg = str(e)
            prefix = f"line {e.lineno}: "
            if e.lineno is not None and msg.startswith(prefix):
                msg = msg[len(prefix):]
            raise Failure("compile", msg, e.lineno)

    def compile(self, source):
        return self._compile_meta(source)[:2]

    # ---- run -----------------------------------------------------------
    def run(self, src, n, args=(), backend="cpu", verify=True, stats=True, fast=False):
        """Compile and run once.

        verify: False = trust the backend; True = replay the first `verify_threads` threads on the
        CPU reference (once per program/inputs; a kernel that writes arrays is replayed in full,
        since a prefix would miss other threads' writes); "full" = replay every thread, every call.
        stats: False leaves "stats" and "head" out of the reply, so the result is not read again.
        With verify=False as well, results of a gpu / vulkan call stay on the card: they are
        downloaded only when read, and the next call on the same card uses them in place.
        A large result of a gpu call whose kernel writes no array stays there too (unless verify
        is "full"): "stats" and "head" are taken on the card, the same bits as from a download.
        fast: True lets the card (backend "gpu" only) fuse f32 multiply-add and approximate
        division, so f32 results may differ from the CPU reference; it needs verify=False.
        """
        return self._run(src, n, args, backend, verify, public=True, stats=stats, fast=fast)

    def _run(self, src, n, args, backend, verify, public, stats, fast=False):
        """run(); public=False stores the results as temporaries a scan or reduce may drop."""
        mode = "full" if verify == "full" else ("sample" if verify else None)
        if backend not in BACKENDS:
            return Failure("request", f"backend must be one of {list(BACKENDS)}").as_dict()
        if not isinstance(fast, bool):
            return Failure("request", "fast must be true or false").as_dict()
        if fast and backend != "gpu":
            return Failure("request", "fast needs backend 'gpu' (CUDA)").as_dict()
        if fast and mode:
            return Failure("request", "fast results need not match the CPU bit for bit; pass verify=False").as_dict()
        try:
            self._live()
            program, kinds, phash, written = self._compile_meta(src)
            scalars, arrays = self._bind(program, kinds, args, None if mode else backend)
            key = (phash, n, _scalar_words(program, scalars), tuple(a[0] for a in arrays), backend, mode, fast)
            with self._lock:
                hit = self._cache.get(key)
                if hit is not None and public:
                    self._public.update(_result_handles(hit))
            if hit is not None:
                if stats and "out" in hit and "stats" not in hit:
                    hit = {**hit, **_summary(self.read(hit["out"]))}
                    with self._lock:
                        if key in self._cache:
                            self._cache[key] = hit
                return {**hit, "cached": True}
            stays = self._stays_on_card(program, n, backend, mode, stats, written)
            keep = key if stays else None
            result = self._execute(program, phash, n, scalars, arrays, backend, mode, public, stats, keep, written, fast)
        except Failure as f:
            return f.as_dict()
        with self._lock:
            made = _result_handles(result)
            if all(map(self._known, made)):  # not freed meanwhile
                self._cache[key] = result
                self._index(key, [h for h, _ in arrays] + made)
        return {**result, "cached": False}

    def _stays_on_card(self, program, n, backend, mode, stats, written):
        """Whether the results of this call need no download before the reply."""
        if backend == "cpu":
            return False
        if not (mode or stats):
            return True
        # CUDA can also answer from the card: a sampled check reads only the first threads and
        # the summary is folded there. Written arrays would have to be compared in full, and a
        # raced write must not get a handle that names the call rather than the content.
        return (backend == "gpu" and mode != "full" and not written and program.returns != "none"
                and n >= card_summary.MIN_VALUES and (mode is None or n > self.verify_threads))

    def _bind(self, program, kinds, args, in_place):
        """Scalars and (handle, words) per array. `in_place` is the backend that may use arrays
        where they are (a _Remote stands for the words); None needs every word on the host."""
        args = list(args)
        if len(args) != len(kinds):
            raise Failure("request", f"expected {len(kinds)} args after t, got {len(args)}")
        scalars, arrays = [], []
        for arg, kind in zip(args, kinds):
            if kind in DTYPES:
                if isinstance(arg, bool) or not isinstance(arg, (int, float)):
                    raise Failure("request", f"scalar {kind} needs a number, got {arg!r}")
                scalars.append(float(arg) if kind == "f32" else int(arg))
            else:
                if not isinstance(arg, str):
                    raise Failure("request", f"array {kind} needs a handle, got {arg!r}")
                arrays.append((arg, self._operand(arg, ARRAY_TYPES[kind], in_place)))
        return scalars, arrays

    def _operand(self, handle, dtype, in_place):
        with self._lock:
            remote = self._remote.get(handle)
        here = {"gpu": self._device, "vulkan": self._vulkan}
        if remote is not None and remote.dtype == dtype and in_place in here \
                and remote.dev in (None, here[in_place]):
            return remote
        return self._array(handle, dtype)[0]

    def _execute(self, program, phash, n, scalars, arrays, backend, mode, public, stats, keep, written=None, fast=False):
        """keep: the recipe naming results to leave on the card, or None to download them."""
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise Failure("request", "n must be a non-negative integer")
        if written is None:
            written = _written_slots(program)
        seen = {}           # read from a return value while it is still only on the card

        def look(dev, buf):
            if mode:
                seen["first"] = dev.download(buf, self.verify_threads)
            if stats:
                in_use = {h for h, _ in arrays}
                seen["summary"] = card_summary.summarise(dev, buf, n, program.returns, in_use)

        on_card = keep is not None and program.returns != "none" and (mode or stats)
        # an unchecked run of the same call may have given the caller this handle already
        held = on_card and self._known(_derived_handle(keep, -1))
        got = self._call(program, phash, n, scalars, arrays, backend, keep, fast,
                         **({"look": look} if on_card else {}))
        if mode and backend != "cpu":
            try:
                self._verify(program, phash, n, scalars, arrays, backend, mode,
                             [seen["first"], *got[1:]] if on_card else got, written)
            except Failure:
                if on_card and not held:
                    self._drop([got[0]])
                raise
        out, after = got[0], got[1:]
        result = {"ok": True, "arrays": [
            self._result(a, t, public) if slot in written
            else self._unchanged(arrays[slot][0], arrays[slot][1], t, public)
            for slot, (a, t) in enumerate(zip(after, program.arrays))]}
        if program.returns != "none":
            result["out"] = self._result(out, program.returns, public)
            if stats:
                if seen.get("summary") is not None:
                    found, head = seen["summary"]
                    result.update(stats={k: _plain(v) for k, v in found.items()},
                                  head=[_plain(v) for v in _view(head, program.returns)])
                else:    # downloaded already, or only the host gives these numbers exactly
                    values = self.read(result["out"]) if on_card else _view(out, program.returns)
                    result.update(_summary(values))
        return result

    def _result(self, got, dtype, public):
        """The handle of a result: `got` is its words, or the handle it already has on the card."""
        if not isinstance(got, str):
            return self._store(got, dtype, public, copy=False)["h"]
        if public:
            with self._lock:
                self._public.add(got)
        return got

    def _verify(self, program, phash, n, scalars, arrays, backend, mode, got, written=None):
        if written is None:
            written = _written_slots(program)
        prefix = mode == "sample" and n > self.verify_threads and not written
        count = self.verify_threads if prefix else n
        key = (phash, backend, tuple(h for h, _ in arrays), _scalar_words(program, scalars), count, prefix)
        with self._lock:
            if key in self._verified:
                return
        want = self._call(program, phash, count, scalars, arrays, "cpu")
        kinds = [program.returns, *program.arrays]
        if prefix:  # thread t's result does not depend on n, so the first threads are a fair sample
            same = _same_bits(want[0], got[0][:count], kinds[0])
        else:
            same = all(_same_bits(a, b, kind) for a, b, kind in zip(want, got, kinds))
        if not same:
            raise Failure("verify", f"{backend} differs from the CPU reference")
        with self._lock:
            self._verified.add(key)
            self._index(key, key[2])

    def _executor(self, backend):
        """(label, hardware name) of what ran a call: counters, logs and bundles tell cards apart.
        The session always uses card 0; Vulkan reports no index, so it is labelled by name only."""
        dev = self._device if backend == "gpu" else None
        return (dev.gpu.label, dev.gpu.name) if dev is not None else (backend, None)

    def _call(self, program, phash, n, scalars, arrays, backend, keep=None, fast=False, look=None):
        """look(dev, buffer of the return value) runs on the card after a successful gpu launch."""
        started = time.perf_counter()
        number = diagnostics.next_launch()
        try:
            if backend == "gpu":
                result = self._call_resident(program, phash, n, scalars, arrays, keep, fast, look)
            elif backend == "vulkan":
                result = self._call_vulkan(program, phash, n, scalars, arrays, keep)
            else:
                copies = [bits.copy() for _, bits in arrays]
                result = [rust_core.run(program, n, scalars, copies, backend=backend)] + copies
        except (rust_core.RustError, Fault) as e:
            if not diagnostics.is_fault(e):
                raise Failure("run", str(e))
            label, hardware = self._executor(backend)
            diagnostics.COUNTERS.add(label, faults=1)
            launches = getattr(e, "launches", None) or (number, number)
            where = diagnostics.describe_fault(e, program, n, scalars, [self._array(h)[0] for h, _ in arrays],
                                               label, hardware, launches)
            details = {k: where[k] for k in ("thread", "pc", "bundle") if where[k] is not None}
            raise Failure("run", where["message"],
                          details={**details, "device": label, "launches": list(launches)})
        except (ValueError, OSError, CudaError) as e:
            raise Failure("run", f"{backend} unavailable or rejected the call: {e}")
        diagnostics.COUNTERS.add(self._executor(backend)[0], calls=1, threads=n,
                                 seconds=time.perf_counter() - started)
        return result

    def _empty_call(self, arrays):
        return [np.zeros(0, np.uint32)] + [self._array(h)[0].copy() for h, _ in arrays]

    def _inputs(self, dev, arrays, written, in_use, scratch):
        """A device buffer per array. Arrays the kernel writes get a buffer of their own (added
        to `scratch`), so the cached copy of the input stays valid."""
        bufs = []
        for slot, (handle, bits) in enumerate(arrays):
            def words(handle=handle, bits=bits):
                return self._array(handle)[0] if isinstance(bits, _Remote) else bits

            if slot not in written:
                bufs.append(dev.resident(handle, bits.nbytes, words, in_use))
                continue
            bufs.append(dev.take(bits.nbytes, in_use))
            scratch.append((bufs[-1], bits.nbytes))
            if isinstance(bits, _Remote) and bits.dev is None:
                dev.zero(bufs[-1], bits.size)
            else:
                dev.upload(bufs[-1], words())
        return bufs

    def _outputs(self, dev, program, arrays, bufs, out, n, keep, scratch):
        """[return values, one per array]: words for what is downloaded, the handle for what
        stays on the card (its buffer then leaves `scratch`)."""
        written = _written_slots(program)

        def take_out(slot, buf, dtype, size):
            if keep is None:
                return dev.download(buf, size)
            handle = _derived_handle(keep, slot)
            self._leave_on_card(dev, handle, buf, dtype, size)
            scratch.remove((buf, 4 * size))
            return handle

        if program.returns != "none":
            first = take_out(-1, out, program.returns, n)
        else:   # only a verified call compares these words; otherwise nobody reads them
            first = dev.download(out, n) if keep is None else np.zeros(0, np.uint32)
        return [first] + [take_out(slot, buf, program.arrays[slot], arrays[slot][1].size)
                          if slot in written else arrays[slot][1]
                          for slot, buf in enumerate(bufs)]

    def _call_resident(self, program, phash, n, scalars, arrays, keep, fast, look=None):
        """CUDA with one shared context, cached kernels and inputs kept on the device."""
        if n == 0:
            return self._empty_call(arrays)
        if self._device is None:
            with self._lock:
                if self._device is None:
                    self._device = _Device(self.resident_bytes, self.device_share,
                                           self._fetch, index=self.device, stream=True)
        dev = self._device
        written = _written_slots(program)
        in_use = {h for h, _ in arrays}
        with dev.lock:
            dev.bind()
            runner = self._runners.get((phash, fast))
            if runner is None:
                runner = Runner(dev.gpu, program, fast=fast)
                runner.stream = dev.stream
                self._runners[phash, fast] = runner
            scratch, done = [], False
            try:
                bufs = self._inputs(dev, arrays, written, in_use, scratch)
                out = dev.take(4 * n, in_use)
                scratch.append((out, 4 * n))
                out.zero(dev.stream)
                runner.reset_status()
                runner.launch(n, out, scalars, [(buf, bits.size) for buf, (_, bits) in zip(bufs, arrays)])
                runner.check()
                if look is not None:
                    look(dev, out)
                got = self._outputs(dev, program, arrays, bufs, out, n, keep, scratch)
                done = True
                return got
            finally:
                for buf, nbytes in scratch:   # a failed call may leave a buffer half written
                    if done:
                        dev.give(buf, nbytes)
                    else:
                        dev.release(buf)

    def _call_vulkan(self, program, phash, n, scalars, arrays, keep):
        """Vulkan with one shared device, cached pipelines and inputs kept on the device.

        Same rules as the CUDA path.
        """
        if n == 0:
            return self._empty_call(arrays)
        if self._vulkan is None:
            with self._lock:
                if self._vulkan is None:
                    self._vulkan = _VulkanDevice(self.resident_bytes // 2, self.device_share,
                                                 self._fetch, index=self.device)
        dev = self._vulkan
        written = _written_slots(program)
        in_use = {h for h, _ in arrays}
        with dev.lock:
            scratch, done = [], False
            try:
                ids = self._inputs(dev, arrays, written, in_use, scratch)
                out = dev.take(4 * n, in_use)   # Rust reuses an output of the same size
                scratch.append((out, 4 * n))
                dev.call("run", key=int(phash[:13], 16), program=asdict(program), n=n,
                         scalars=list(_scalar_words(program, scalars)),
                         arrays=ids, out=out)
                got = self._outputs(dev, program, arrays, ids, out, n, keep, scratch)
                done = True
                return got
            finally:
                for i, nbytes in scratch:
                    if done:
                        dev.give(i, nbytes)
                    else:
                        dev.release(i)

    # ---- batch / fork --------------------------------------------------
    def batch(self, cands, n, args=(), backend="cpu", verify=True):
        """Run candidates over the same snapshot concurrently; one small result each.

        Each candidate is {"src": ..., "args": [...]}; missing args use the shared ones.
        """
        def one(c):
            if not isinstance(c, dict) or "src" not in c:
                return Failure("request", "candidate needs src").as_dict()
            return self.run(c["src"], c.get("n", n), c.get("args", args), c.get("backend", backend), verify)

        with ThreadPoolExecutor(max_workers=max(1, min(self.workers, len(cands)))) as pool:
            return list(pool.map(one, cands))

    # ---- reduce --------------------------------------------------------
    def reduce(self, handle, fn="add", dtype="i32", backend="cpu"):
        """Pairwise tree reduction in a fixed order, so floats give the same bits everywhere."""
        if fn not in REDUCERS:
            raise Failure("request", f"fn must be one of {sorted(REDUCERS)}")
        bits, held = self._array(handle)
        if held != dtype or not bits.size:
            raise Failure("request", f"handle must be a non-empty {dtype} array")

        def make(step):
            current, size = handle, bits.size
            while size > 1:
                levels = min(5, max(1, (size - 1).bit_length()))
                size = -(-size >> levels)
                current = step(_reduce_kernel(fn, dtype, levels), size, [current])
            return _plain(_view(self._array(current)[0], dtype)[0]), []

        return {"value": self._chain(("reduce", handle, fn, dtype, backend), backend, make)}

    # ---- scan ----------------------------------------------------------
    def scan(self, handle, fn="add", dtype="i32", inclusive=True, backend="cpu"):
        """Prefix scan (Hillis-Steele): log2(n) kernel steps whose order is fixed, so floats are reproducible.

        Exclusive scan exists for add only (its identity is 0); min and max have no identity here.
        """
        if fn not in REDUCERS or (not inclusive and fn != "add"):
            raise Failure("request", "scan fn must be add, min or max; exclusive only for add")
        bits, held = self._array(handle)
        if held != dtype or not bits.size:
            raise Failure("request", f"handle must be a non-empty {dtype} array")
        src = "\n".join([f"def scan_step(t: index, a: {dtype}s, d: i32) -> {dtype}:", "    x = a[t]",
                         "    if t >= d:", "        y = a[t - d]", *_fold_lines(fn, "x", "y", 2), "    return x\n"])
        def make(step):
            current, d = handle, 1
            while d < bits.size:
                current = step(src, bits.size, [current, d])
                d *= 2
            if not inclusive:
                zero = "0.0" if dtype == "f32" else "0"
                shift = ("def shift(t: index, a: %ss) -> %s:\n    x = %s\n    if t > 0:\n        x = a[t - 1]\n    return x\n"
                         % (dtype, dtype, zero))
                current = step(shift, bits.size, [current])
            return current, [current]

        final = self._chain(("scan", handle, fn, dtype, inclusive, backend), backend, make)
        return {"h": final, "n": int(bits.size), "head": self.get(final)["values"]}

    def _chain(self, key, backend, make):
        """An op built from several kernel steps: cache its result, drop the steps between.

        make(step) returns (result, handles the result names); those are kept for the caller.
        Content addressing lets a step share a handle with an array a caller holds, so only
        handles no caller has seen are dropped. Chains run one at a time for the same reason.
        """
        with self._chain_lock:
            with self._lock:
                hit = self._cache.get(key)
                if hit is not None and all(map(self._known, hit[1])):
                    self._public.update(hit[1])
                    return hit[0]
            made, keep = [], []

            def step(src, n, args):
                made.append(self._step(self._run(src, n, args, backend, False, public=False, stats=False))["out"])
                return made[-1]

            try:
                result, keep = make(step)
                with self._lock:
                    self._public.update(keep)
                    self._cache[key] = (result, keep)
                    self._index(key, [key[1], *keep])
            finally:
                with self._lock:
                    temporary = set(made) - set(keep) - self._public
                self._drop(temporary)
            return result

    @staticmethod
    def _step(result):
        if not result["ok"]:
            details = {k: v for k, v in result.items() if k not in ("ok", "stage", "err", "line")}
            raise Failure(result["stage"], result["err"], result.get("line"), details)
        return result

    # ---- pipeline ------------------------------------------------------
    def pipe(self, steps, bind=None, backend="cpu", verify=True):
        """Several kernel launches in one call, so a model sends one request instead of many.

        `bind` maps names to handles. A step is {"src", "n", "args", "out"?, "arrays"?}: an arg
        string starting with "$" is read from the names; "out" names the returned array and
        "arrays" names the arrays the kernel wrote, in parameter order. Returns the names and
        the result of the last step; a failure reports the step number.
        """
        names = dict(bind or {})
        if not isinstance(steps, list) or not steps:
            raise Failure("request", "pipe needs a non-empty list of steps")
        last = None
        for number, step in enumerate(steps):
            try:
                if not isinstance(step, dict) or "src" not in step or "n" not in step:
                    raise Failure("request", "step needs src and n")
                args = [self._lookup(names, a) for a in step.get("args", [])]
                last = self._step(self.run(step["src"], step["n"], args, step.get("backend", backend), verify))
                if "out" in step:
                    if "out" not in last:
                        raise Failure("request", "kernel returns None, so it has no out")
                    names[step["out"]] = last["out"]
                for name, handle in zip(step.get("arrays", []), last["arrays"]):
                    names[name] = handle
            except Failure as f:
                raise Failure(f.stage, f"step {number}: {f.err}", f.line, f.details) from f
        return {"names": names, "last": last}

    @staticmethod
    def _lookup(names, arg):
        if isinstance(arg, str) and arg.startswith("$"):
            if arg[1:] not in names:
                raise Failure("request", f"unknown name {arg}")
            return names[arg[1:]]
        return arg

    # ---- JSON protocol -------------------------------------------------
    def handle(self, request):
        try:
            op = request.get("op")
            if op == "put":
                return {"ok": True, **self.put(request["values"], request.get("dtype", "i32"))}
            if op == "run":
                return self.run(request["src"], request["n"], request.get("args", []),
                                request.get("backend", "cpu"), request.get("verify", True),
                                fast=request.get("fast", False))
            if op == "batch":
                return {"ok": True, "results": self.batch(request["cands"], request["n"], request.get("args", []),
                                                         request.get("backend", "cpu"), request.get("verify", True))}
            if op == "reduce":
                return {"ok": True, **self.reduce(request["h"], request.get("fn", "add"),
                                                  request.get("dtype", "i32"), request.get("backend", "cpu"))}
            if op == "scan":
                return {"ok": True, **self.scan(request["h"], request.get("fn", "add"), request.get("dtype", "i32"),
                                                request.get("inclusive", True), request.get("backend", "cpu"))}
            if op == "pipe":
                return {"ok": True, **self.pipe(request["steps"], request.get("bind"), request.get("backend", "cpu"),
                                                request.get("verify", True))}
            if op == "get":
                return {"ok": True, **self.get(request["h"], request.get("start", 0), request.get("count", 8))}
            if op == "free":
                return {"ok": True, **self.free(request["hs"])}
            if op == "usage":
                return {"ok": True, **self.usage()}
            if op == "counters":
                return {"ok": True, "counters": diagnostics.COUNTERS.snapshot()}
            if op == "close":
                self.close()
                return {"ok": True}
            raise Failure("request", f"unknown op {op!r}")
        except Failure as f:
            return f.as_dict()
        except (KeyError, TypeError, AttributeError) as e:
            return Failure("request", f"bad request: {e!r}").as_dict()


def _summary(values):
    """What a reply says about a result so a model need not read it."""
    return {"stats": _stats(values), "head": [_plain(v) for v in values[:8]]}


def _stats(values):
    if not values.size:
        return {"n": 0}
    if values.dtype == np.float32:
        finite = values[np.isfinite(values)]
        if finite.size != values.size:
            return {"n": int(values.size), "nonfinite": int(values.size - finite.size),
                    **_float_stats(finite)}
        return {"n": int(values.size), **_float_stats(finite)}
    return {"n": int(values.size), "min": int(values.min()), "max": int(values.max()),
            "sum": int(values.astype(np.int64).sum())}


def _float_stats(finite):
    if not finite.size:
        return {}
    return {"min": _plain(finite.min()), "max": _plain(finite.max()), "sum": _plain(finite.astype(np.float64).sum())}


def _param_kinds(source):
    """Type names of the parameters after the thread index, in order."""
    fn = kernel_of(ast.parse(textwrap.dedent(source)))
    return [a.annotation.id for a in fn.args.args[1:]]


def _same_bits(want, got, dtype):
    """Equal bits; for f32 any two NaNs are equal, since the CPU and the cards write different
    NaN payloads (0x7fc00000 and 0x7fffffff) for the same IEEE result."""
    if np.array_equal(want, got):
        return True
    if dtype != "f32" or want.shape != got.shape:
        return False
    return bool(np.all((want == got) | (np.isnan(want.view(np.float32)) & np.isnan(got.view(np.float32)))))


@functools.lru_cache(maxsize=512)
def _written_in(code):
    return frozenset(a for op, _, a, _ in map(unpack, code) if NAMES[op] in WRITES)


def _written_slots(program):
    """Array slots the program stores to; the others are only read. Remembered per code, since
    every call on the card asks again for the same few kernels (decoding was ~1/5 of the Python
    side of a call). A pure function of the code words, so a changed program cannot be stale."""
    return _written_in(tuple(program.code))


def _scalar_words(program, scalars):
    """The 32-bit words a kernel receives for its scalars. Also how caches compare them: as
    numbers 0.0 == -0.0, but the kernel sees different bits and may give different results."""
    return tuple(int(np.float32(v).view(np.uint32)) if t == "f32" else int(v) & 0xFFFFFFFF
                 for t, v in zip(program.scalars, scalars))


def _result_handles(result):
    return list(result.get("arrays", ())) + ([result["out"]] if "out" in result else [])


class _Pool:
    """Device copies of read-only inputs plus spare scratch buffers, under one byte cap.

    The cap is limit_bytes, lowered to what we hold plus `share` of the memory the driver
    reports free, so the cache gives way when other programs fill the card. Room is made
    before allocating: spares go first, then the copies used longest ago. Subclasses
    supply _new, upload, download, zero, release and _free_bytes.

    A held buffer may be the only copy of a result: save(handle) is called before one is
    evicted, so its owner can download it first.
    """

    MAX_SPARES = 64   # a workload of ever-changing sizes must not pile up buffers to search

    def __init__(self, limit_bytes, share, save=lambda handle: None):
        self.save = save
        self.lock = threading.RLock()
        self.limit, self.share = limit_bytes, share
        self._held = {}    # handle -> (buffer, bytes), used longest ago first
        self._spare = []   # (bytes, buffer) ready for reuse, oldest first
        self.used = 0      # bytes in _held and _spare
        self.reused = 0    # scratch requests served from _spare

    def cap(self):
        free = self._free_bytes()
        return self.limit if free is None else min(self.limit, self.used + int(free * self.share))

    def resident(self, handle, nbytes, words, in_use):
        """The buffer holding `handle`, uploading words() when the card has no copy."""
        held = self._held.pop(handle, None)
        if held is None:
            bits = words()
            buf = self.take(nbytes, in_use)
            self.upload(buf, bits)
            held = (buf, nbytes)
            self.used += nbytes
        self._held[handle] = held            # most recently used goes last
        return held[0]

    def adopt(self, handle, buf, nbytes):
        """Hold a buffer a kernel has just filled as the copy of `handle`."""
        self._held[handle] = (buf, nbytes)
        self.used += nbytes

    def read(self, handle, size):
        with self.lock:
            self._prepare()
            return self.download(self._held[handle][0], size)

    def take(self, nbytes, in_use):
        """A buffer of exactly nbytes: a spare when one fits, else a new one after making room."""
        for i in range(len(self._spare) - 1, -1, -1):
            if self._spare[i][0] == nbytes:
                self.used -= nbytes
                self.reused += 1
                return self._spare.pop(i)[1]
        cap = self.cap()
        while self._spare and self.used + nbytes > cap:
            size, buf = self._spare.pop(0)
            self.used -= size
            self.release(buf)
        for old in [h for h in self._held if h not in in_use]:
            if self.used + nbytes <= cap:
                break
            self.save(old)
            self._drop_held(old)
        return self._new(nbytes)

    def give(self, buf, nbytes):
        """Keep a finished buffer for the next call of the same size, within the limits."""
        while self._spare and (self.used + nbytes > self.limit or len(self._spare) >= self.MAX_SPARES):
            size, old = self._spare.pop(0)
            self.used -= size
            self.release(old)
        if self.used + nbytes > self.limit:
            self.release(buf)
            return
        self._spare.append((nbytes, buf))
        self.used += nbytes

    def forget(self, handles):
        """Drop the copies of freed handles. Their buffers become spares: a loop of run and free
        would otherwise return memory to the driver and ask for it again on every turn."""
        with self.lock:
            self._prepare()
            for h in handles:
                if h in self._held:
                    buf, nbytes = self._held.pop(h)
                    self.used -= nbytes
                    self.give(buf, nbytes)

    def _drop_held(self, handle):
        buf, nbytes = self._held.pop(handle)
        self.used -= nbytes
        self.release(buf)

    def close(self):
        with self.lock:
            self._prepare()
            for buf, _ in self._held.values():
                self.release(buf)
            for _, buf in self._spare:
                self.release(buf)
            self._held, self._spare, self.used = {}, [], 0

    def usage(self):
        with self.lock:
            return {"used": self.used, "held": len(self._held), "spare": len(self._spare),
                    "reused": self.reused, "limit": self.limit}

    def _prepare(self):
        """Hook run before freeing outside a call (CUDA binds its context)."""


class _Device(_Pool):
    """One CUDA context for the session."""

    def __init__(self, limit_bytes, share, *save, index=0, stream=False):
        import ctypes as C
        super().__init__(limit_bytes, share, *save)
        self.gpu = Gpu(index)
        ctx = C.c_void_p()
        self.gpu._ck(self.gpu.cu.cuCtxGetCurrent(C.byref(ctx)))
        self._ctx = ctx
        self.stream = self.gpu.stream() if stream else None

    def bind(self):
        """Make the shared context current on the calling thread (batch uses a thread pool)."""
        self.gpu._ck(self.gpu.cu.cuCtxSetCurrent(self._ctx))

    _prepare = bind

    def _new(self, nbytes):
        return self.gpu.alloc(nbytes)

    def upload(self, buf, bits):
        if self.stream is not None:
            buf.upload_in_order(bits, self.stream)
        else:
            buf.upload(bits)

    def download(self, buf, size):
        return buf.download(size, stream=self.stream)

    def zero(self, buf, size):
        buf.zero(self.stream)

    def release(self, buf):
        buf.free()

    def close(self):
        with self.lock:
            super().close()
            if self.stream is not None:
                self.bind()
                self.gpu.free_stream(self.stream)
                self.stream = None

    def _free_bytes(self):
        import ctypes as C
        free, total = C.c_size_t(), C.c_size_t()
        self.gpu._ck(self.gpu.cu.cuMemGetInfo_v2(C.byref(free), C.byref(total)))
        return free.value


class _VulkanDevice(_Pool):
    """One Vulkan device for the session. Buffers are ids; Rust allocates on first use."""

    def __init__(self, limit_bytes, share, *save, index=0):
        super().__init__(limit_bytes, share, *save)
        self.ctx = rust_core.vulkan_resident("open", device=index)["ctx"]
        self._next = 0

    def __del__(self):
        if getattr(self, "ctx", None) is not None:
            self.close()

    def close(self):
        with self.lock:
            if self.ctx is None:
                return
            super().close()
            rust_core.vulkan_resident("close", ctx=self.ctx)
            self.ctx = None

    def call(self, op, data=None, **args):
        return rust_core.vulkan_resident(op, data, ctx=self.ctx, **args)

    def _new(self, nbytes):
        self._next += 1
        return self._next

    def upload(self, i, bits):
        self.call("upload", np.ascontiguousarray(bits), id=i)

    def download(self, i, size):
        words = np.empty(size, np.uint32)
        self.call("download", words, id=i)
        return words

    def zero(self, i, size):
        self.upload(i, np.zeros(size, np.uint32))

    def release(self, i):
        self.call("free", id=i)

    def _free_bytes(self):
        budget = self.call("budget")   # None when the driver gives no estimate
        return None if budget is None else budget[0]


def _program_hash(program):
    body = json.dumps(asdict(program), sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def serve(stdin=sys.stdin, stdout=sys.stdout):
    session = Session()
    for line in stdin:
        if not line.strip():
            continue
        try:
            reply = session.handle(json.loads(line))
        except json.JSONDecodeError as e:
            reply = Failure("request", f"invalid JSON: {e.msg}").as_dict()
        stdout.write(json.dumps(reply, separators=(",", ":"), allow_nan=False) + "\n")
        stdout.flush()


if __name__ == "__main__":
    serve()
