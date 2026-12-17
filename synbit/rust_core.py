"""Rust core binding. Python supplies parsing and NumPy interoperability only.

Build with `python -m synbit.rust_core build`. Set SYNBIT_CORE_LIBRARY to use
an explicitly selected library instead of the local Cargo release output.
"""
import ast
import contextlib
import ctypes as C
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import textwrap
import threading
import weakref

import numpy as np

from . import power
from .desugar import DesugarError, locals_of, prepare
from .isa import Program

ROOT = Path(__file__).resolve().parent.parent
_lib = None


class RustError(ValueError):
    def __init__(self, msg, lineno=None):
        text = str(msg)
        if lineno is None and text.startswith("line "):
            head, _, _ = text.partition(": ")
            if head[5:].isdigit():
                lineno = int(head[5:])
        super().__init__(text)
        self.lineno = lineno


class _ResultMemory:
    """Memory of large GPU results, used again once nothing refers to it.

    The card copies 64 MB back in a few ms, but a new NumPy array costs about as
    much again in first-touch page faults. Only the CUDA path uses this: it
    overwrites every element, so old contents never show.
    """

    MINIMUM = 1 << 20  # smaller blocks are already reused by the allocator

    def __init__(self, keep):
        self.keep = keep  # bytes of unused memory held on to; 0 turns this off
        self.reused = 0
        self._idle = []  # oldest first
        self._lock = threading.RLock()  # a collection inside the lock may run _release

    def idle_bytes(self):
        with self._lock:
            return sum(a.nbytes for a in self._idle)

    def array(self, n):
        return self.take(n)[0]

    def take(self, n):
        """An array of n words, and whether its memory has been used before."""
        if not self.MINIMUM <= 4 * n <= self.keep:
            return np.zeros(n, np.uint32), False
        used_before = False
        with self._lock:
            for i in range(len(self._idle) - 1, -1, -1):
                if self._idle[i].size == n:
                    base = self._idle.pop(i)
                    self.reused += 1
                    used_before = True
                    break
            else:
                base = np.empty(n, np.uint32)
        # The result and all its views hold `owner`: when the last one is gone
        # the memory under it is free for the next call.
        owner = (C.c_uint32 * n).from_buffer(base)
        weakref.finalize(owner, self._release, base).atexit = False
        return np.ndarray(n, np.uint32, buffer=owner), used_before

    def _release(self, base):
        with self._lock:
            self._idle.append(base)
            while self._idle and self.idle_bytes() > self.keep:
                self._idle.pop(0)


_results = _ResultMemory(int(os.environ.get("SYNBIT_RESULT_MB", "128")) << 20)


def _load():
    global _lib
    if _lib is None:
        name = "synbit_core.dll" if os.name == "nt" else ("libsynbit_core.dylib" if sys.platform == "darwin" else "libsynbit_core.so")
        path = os.environ.get("SYNBIT_CORE_LIBRARY")
        if not path:
            packaged = Path(__file__).with_name(name)  # wheel ships the core next to this file
            path = str(packaged if packaged.is_file() else ROOT / "rust" / "target" / "release" / name)
        lib = C.CDLL(path)
        lib.synbit_request.argtypes = [C.c_char_p]
        lib.synbit_request.restype = C.c_void_p
        lib.synbit_free.argtypes = [C.c_void_p]
        lib.synbit_free.restype = None
        lib.synbit_vulkan_steps.argtypes = [C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_size_t]
        lib.synbit_vulkan_steps.restype = C.c_void_p
        lib.synbit_vulkan_resident.argtypes = [C.c_char_p, C.c_void_p, C.c_size_t]
        lib.synbit_vulkan_resident.restype = C.c_void_p
        lib.synbit_cuda_resident.argtypes = [C.c_char_p, C.c_void_p, C.c_size_t]
        lib.synbit_cuda_resident.restype = C.c_void_p
        lib.synbit_run.argtypes = [C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.c_size_t, C.c_void_p, C.c_size_t]
        lib.synbit_run.restype = C.c_void_p
        _lib = lib
    return _lib


def request(op, **args):
    lib = _load()
    return _reply(lib, lib.synbit_request(json.dumps({"op": op, **args}, allow_nan=False).encode("utf8")))


def _reply(lib, ptr):
    if not ptr:
        raise RustError("Rust core returned no response")
    try:
        response = json.loads(C.string_at(ptr))
    finally:
        lib.synbit_free(ptr)
    if "error" in response:
        raise RustError(response["error"])
    return response["ok"]


def _ast(node):
    if isinstance(node, ast.Constant):
        out = {"_type": "Constant", "lineno": getattr(node, "lineno", None)}
        value = node.value
        if isinstance(value, int) and not isinstance(value, bool):
            # Preserve arbitrary precision until Rust lowers the literal to 32 bits.
            out["integer"] = str(value)
        elif isinstance(value, float):
            # JSON cannot represent infinities or NaN. Send the exact f64 bits.
            out["float_bits"] = str(struct.unpack("<Q", struct.pack("<d", value))[0])
        elif value is None or isinstance(value, (str, bool)):
            out["value"] = value
        # Keep unsupported literals as Constant nodes so Rust can diagnose their use.
        return out
    if isinstance(node, ast.AST):
        out = {"_type": type(node).__name__, **{name: _ast(value) for name, value in ast.iter_fields(node)}}
        lineno = getattr(node, "lineno", None)
        if lineno is not None:
            out["lineno"] = lineno
        return out
    if isinstance(node, list):
        return [_ast(item) for item in node]
    return node


def compile_source(source, budget=1 << 24):
    tree = ast.parse(textwrap.dedent(source))
    try:
        fn = prepare(tree)
    except DesugarError as e:
        raise RustError(str(e), e.lineno) from e
    locals_ = locals_of(fn)
    return Program(**request("compile", tree={"function": _ast(fn), "locals": locals_}, budget=budget))


def compile_kernel(fn, budget=1 << 24):
    import inspect
    return compile_source(inspect.getsource(fn), budget)


def encode(program):
    return bytes(request("encode", program=asdict(program)))


def decode(data):
    return Program(**request("decode", data=list(bytes(data))))


def translate(program, arch, fast=False):
    """PTX of a program. fast: f32 arithmetic need not match the CPU bit for bit (see ptx.rs)."""
    return request("ptx", program=asdict(program), arch=int(arch), fast=fast)


def run(program, n, scalars=(), arrays=(), backend="gpu", device=0):
    """Execution, device ownership and fault checking run inside Rust.

    Arrays are passed by pointer and updated in place (no text conversion);
    only the program and scalars travel as JSON. CUDA keeps one context per
    device with its compiled kernels and buffers between calls; so does Vulkan.
    """
    return _run(program, n, scalars, arrays, backend, device, False)[0]


def run_timed(program, n, scalars=(), arrays=(), backend="gpu", device=0):
    """Like run(), also returning the GPU-measured kernel time in ms (Vulkan only, else None).

    Vulkan timing uses a one-shot session (device setup on every call)."""
    return _run(program, n, scalars, arrays, backend, device, True)


def _run(program, n, scalars, arrays, backend, device, timing):
    if backend not in ("gpu", "cpu", "vulkan", "auto"):
        raise ValueError("backend must be 'gpu' (CUDA), 'vulkan', 'cpu' or 'auto'")
    if len(scalars) != len(program.scalars) or len(arrays) != len(program.arrays):
        raise ValueError("wrong number of arguments")
    for a in arrays:
        if a.dtype != np.uint32 or a.ndim != 1 or not a.flags.writeable:
            raise ValueError("arrays must be writable one-dimensional uint32 arrays")
    bits = [int(np.float32(v).view(np.uint32)) if t == "f32" else int(v) & 0xFFFFFFFF
            for t, v in zip(program.scalars, scalars)]
    n = int(n)
    if n < 0:
        raise ValueError("thread count must not be negative")
    # Rust borrows the arrays mutably, so each must be contiguous and distinct;
    # otherwise work on a copy and write it back, in argument order as before.
    work = []
    for a in arrays:
        if not a.flags.c_contiguous or any(np.shares_memory(a, w) for w in work):
            a = a.copy()
        work.append(a)
    # "auto" may end up on the CPU inside Rust.
    with power.full_speed() if backend in ("cpu", "auto") else contextlib.nullcontext():
        if backend == "cpu" and not timing:
            from . import ispc_cpu
            out = ispc_cpu.try_run(program, n, bits, work)
            if out is not None:
                _copy_back(arrays, work)
                return out, None
        out, used_before = _results.take(n) if backend == "gpu" else (np.zeros(n, np.uint32), False)
        text = json.dumps({"backend": backend, "program": asdict(program), "scalars": bits,
                           "interpreted": backend == "cpu" and not timing,
                           "device": int(device), "timing": timing, "out_in_use": used_before},
                          allow_nan=False).encode("utf8")
        count = len(work)
        pointers = (C.c_void_p * count)(*[w.ctypes.data for w in work])
        lengths = (C.c_size_t * count)(*[w.size for w in work])
        lib = _load()
        result = _reply(lib, lib.synbit_run(text, pointers, lengths, count, out.ctypes.data, n))
    _copy_back(arrays, work)
    return out, result.get("kernel_ms")


def _copy_back(arrays, work):
    for a, w in zip(arrays, work):
        if w is not a:
            a[:] = w


def vulkan_steps(programs, steps, buffers, repeats=1, device=0):
    """Run a sequence of launches over shared Vulkan buffers.

    `buffers` are uint32 arrays, uploaded once and updated in place. Each step is
    (program index, threads, scalars, array buffer indices, output buffer index).
    Returns {"ms": [...], "gpu_ms": [...]}: kernel time of each repetition, every
    repetition starting from the uploaded data.
    """
    for i, a in enumerate(buffers):
        if a.dtype != np.uint32 or a.ndim != 1 or not a.flags.writeable or not a.flags.c_contiguous:
            raise ValueError("buffers must be writable contiguous one-dimensional uint32 arrays")
        if any(np.shares_memory(a, b) for b in buffers[:i]):
            raise ValueError("buffers must not overlap")
    encoded = []
    for index, n, scalars, arrays, out in steps:
        types = programs[index].scalars
        if len(scalars) != len(types):
            raise ValueError("wrong number of arguments")
        bits = [int(np.float32(v).view(np.uint32)) if t == "f32" else int(v) & 0xFFFFFFFF
                for t, v in zip(types, scalars)]
        encoded.append({"program": index, "n": n, "scalars": bits, "arrays": list(arrays), "out": out})
    text = json.dumps({"programs": [asdict(p) for p in programs], "steps": encoded,
                       "repeats": repeats, "device": device}).encode("utf8")
    count = len(buffers)
    pointers = (C.c_void_p * count)(*[a.ctypes.data for a in buffers])
    lengths = (C.c_size_t * count)(*[a.size for a in buffers])
    lib = _load()
    return _reply(lib, lib.synbit_vulkan_steps(text, pointers, lengths, count))


def vulkan_resident(op, data=None, **args):
    """One operation on a long-lived Vulkan context (open/alloc/upload/download/free/run/close).

    `data` is a contiguous uint32 array read by upload and filled (so writable) by download.
    """
    return _resident("synbit_vulkan_resident", op, data, args)


def cuda_resident(op, data=None, **args):
    """The same for a CUDA context (open/upload/download/free/run/flush/close)."""
    return _resident("synbit_cuda_resident", op, data, args)


def _resident(entry, op, data, args):
    pointer, size = None, 0
    if data is not None:
        if data.dtype != np.uint32 or data.ndim != 1 or not data.flags.c_contiguous or (op == "download" and not data.flags.writeable):
            raise ValueError("data must be a contiguous one-dimensional uint32 array")
        pointer, size = data.ctypes.data, data.size
    text = json.dumps({"op": op, **args}, allow_nan=False).encode("utf8")
    lib = _load()
    return _reply(lib, getattr(lib, entry)(text, pointer, size))


def build():
    cargo = shutil.which("cargo")
    if cargo is None:
        candidate = Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
        if candidate.is_file():
            cargo = str(candidate)
    if cargo is None:
        raise RuntimeError("Cargo not found; install the Rust toolchain first")
    args, env = [cargo], os.environ.copy()
    # GNU Rust bundles a linker and system import libraries. This avoids a
    # dependency on Visual Studio on Windows; no machine-specific paths needed.
    # Git Bash and MSYS ship an unrelated coreutils `link.exe`; the MSVC linker
    # is the one installed next to the MSVC compiler.
    link, cl = shutil.which("link.exe"), shutil.which("cl.exe")
    if os.name == "nt" and (link is None or cl is None or Path(link).parent != Path(cl).parent):
        subprocess.run([str(Path(cargo).with_name("rustup.exe")), "toolchain", "install",
                        "stable-x86_64-pc-windows-gnu", "--profile", "minimal"], check=True)
        args.append("+stable-x86_64-pc-windows-gnu")
        rustc = str(Path(cargo).with_name("rustc.exe"))
        sysroot = subprocess.check_output([rustc, "+stable-x86_64-pc-windows-gnu", "--print", "sysroot"], text=True).strip()
        tools = Path(sysroot) / "lib" / "rustlib" / "x86_64-pc-windows-gnu" / "bin"
        env["PATH"] = str(tools / "self-contained") + os.pathsep + str(tools / "gcc-ld") + os.pathsep + env["PATH"]
        env["RUSTFLAGS"] = env.get("RUSTFLAGS", "") + " -C linker=x86_64-w64-mingw32-gcc.exe -C link-self-contained=yes"
    subprocess.run(args + ["build", "--release"], cwd=ROOT / "rust", env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["build"]:
        raise SystemExit("Usage: python -m synbit.rust_core build")
    build()
