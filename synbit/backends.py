"""Run a SynBit program on the GPU, two ways:

* Interpreter: one fixed kernel reads the instructions from GPU memory.
* Native: the instructions are translated to CUDA C and compiled.

Both check array bounds and loop budgets and report faults.
"""
import copy
import ctypes as C
from itertools import accumulate

import numpy as np

from . import diagnostics
from .isa import (C_HELPERS, CODE, CSTMT, GROUP, MAX_REGS, MAX_SHARED_WORDS,
                  NAMES, SHARED_OPS, WRITES, Program, grouped, unpack, verify)
from .cpu_ref import FAULTS, Fault

_SIG = ("u32* __restrict__ out, int* status, u32* const* arr, const u32* lens, "
        "const u32* scalars, u32 base, u32 count")

_VM_HELPERS = C_HELPERS + r"""
#define R(x) r[x]
#define A_SLOT a
"""
_INTERPRETER = _VM_HELPERS + r"""
extern "C" __global__ void vm(""" + _SIG + r""",
    const u32* code, const u32* consts, u32 n_scalars, u32 n_regs, int max_back, u32 signed_slots) {
  u32 local = blockIdx.x * blockDim.x + threadIdx.x;
  u32 tid = base + local;
"""

_VM_BODY = r"""
  u32 r[%REGS%];
  for (u32 i = 0; i < n_regs; ++i) r[i] = 0u;
  r[0] = tid;
  for (u32 i = 0; i < n_scalars; ++i) r[1 + i] = scalars[i];
  u32 pc = 0; int budget = max_back;
  %START%
  for (;;) {
    u32 w = code[pc], here = pc++;
    u32 d = (w >> 8) & 255u, a = (w >> 16) & 255u, b = w >> 24;
    switch (w & 255u) {
%CASES%
    }
  }
  %END%
}
"""


def signed_slots(program):
    """Bit i selects signed min/max for array i in the CUDA interpreters."""
    return sum(1 << i for i, t in enumerate(program.arrays) if t == "i32")


def _write(name, cell, value, signed):
    if name == "STORE":
        return f"{cell} = {value};"
    if name == "ATOMIC_ADD":
        return f"atomicAdd(&{cell}, {value});"
    fn = {"ATOMIC_MIN": "atomicMin", "ATOMIC_MAX": "atomicMax"}[name]
    return (f"if ({signed}) {fn}((int*)&{cell}, (int){value}); "
            f"else {fn}(&{cell}, {value});")


def _vm_constants(p, with_shared):
    if not with_shared:
        return p.consts
    # Vị trí đầu và cuối mỗi mảng, đặt trước các hằng số riêng của chương trình.
    return [len(p.shared), *accumulate(p.shared, initial=0), *p.consts]


def _vm_body(with_shared):
    start, end, stop = "if (local >= count) return;", "", "return;"
    if with_shared:
        start = f"""
  __shared__ u32 sh[{MAX_SHARED_WORDS}];
  const u32* offsets = consts + 1;
  u32 slots = consts[0];
  consts += slots + 2;
  for (u32 i = threadIdx.x; i < offsets[slots]; i += blockDim.x) sh[i] = 0;
  __syncthreads();
  bool live = local < count;
  do {{
    if (!live) goto rendezvous;"""
        # Cả luồng đã xong và phần dư của nhóm cuối đều dự điểm chờ vật lý.
        end = """
    done: live = false;
    rendezvous: ;
  } while (__syncthreads_or(live));"""
        stop = "goto done;"
    cases = []
    for name, stmt in CSTMT.items():
        if not with_shared and name in SHARED_OPS:
            continue
        if name == "CONST":
            body = "r[d] = consts[a];"
        elif name in ("SLOAD", "SSTORE"):
            body = f"if (r[b] >= offsets[a + 1] - offsets[a]) {{ atomicMax(status, 1); {stop} }} "
            cell = "sh[offsets[a] + r[b]]"
            body += f"r[d] = {cell};" if name == "SLOAD" else f"{cell} = r[d];"
        elif name == "BARRIER":
            body = "goto rendezvous;"
        elif name == "LOAD":
            body = f"if (r[b] >= lens[a]) {{ atomicMax(status, 1); {stop} }} r[d] = arr[a][r[b]];"
        elif name in WRITES:
            body = f"if (r[b] >= lens[a]) {{ atomicMax(status, 1); {stop} }} "
            body += _write(name, "arr[a][r[b]]", "r[d]", "signed_slots & (1u << a)")
        elif name in ("JMP", "JZ"):
            guard = "" if name == "JMP" else "if (r[d] == 0u) "
            body = (guard + "{ u32 t = a | (b << 8); if (t <= here && --budget < 0) "
                    f"{{ atomicMax(status, 2); {stop} }} pc = t; }}")
        elif name == "RET":
            body = f"out[tid] = r[d]; {stop}"
        else:
            body = stmt
        suffix = "" if name in ("RET", "BARRIER") else " break;"
        cases.append(f"      case {CODE[name]}: {body}{suffix}")
    return (_VM_BODY.replace("%REGS%", str(MAX_REGS)).replace("%CASES%", "\n".join(cases))
            .replace("%START%", start).replace("%END%", end))


def _interpreter_source(with_shared=False):
    return _INTERPRETER + _vm_body(with_shared)


def translate(p: Program):
    """Bitmap program -> straight CUDA C for this one kernel."""
    verify(p)
    ins = [unpack(w) for w in p.code]
    targets = {a | (b << 8) for op, d, a, b in ins if NAMES[op] in ("JMP", "JZ")}
    resumes = [pc + 1 for pc, (op, *_) in enumerate(ins) if op == CODE["BARRIER"]]
    targets.update(resumes)
    lines = [C_HELPERS, '#define R(x) r##x', f'extern "C" __global__ void kernel({_SIG}) {{']
    words = sum(p.shared)
    if words:
        offsets = list(accumulate(p.shared, initial=0))
        lines += [f"  __shared__ u32 sh[{words}];",
                  f"  for (u32 i = threadIdx.x; i < {words}u; i += blockDim.x) sh[i] = 0u;",
                  "  __syncthreads();"]
    lines += ["  u32 local = blockIdx.x * blockDim.x + threadIdx.x;",
              "  u32 tid = base + local;", f"  int budget = {p.budget};"]
    stop = "goto done;" if resumes else "return;"
    if not resumes:
        lines.append("  if (local >= count) return;")
    lines += [f"  u32 r{i} = 0u;" for i in range(p.n_regs)]
    lines.append("  r0 = tid;")
    lines += [f"  r{1 + i} = scalars[{i}];" for i in range(len(p.scalars))]
    lines += [f"  u32* const a{i} = arr[{i}]; const u32 n{i} = lens[{i}];" for i in range(len(p.arrays))]
    if resumes:
        lines += ["  u32 resume = 0;", "  if (local >= count) goto done;"]
    for pc, (op, d, a, b) in enumerate(ins):
        name = NAMES[op]
        if name == "NOP":
            s = ";"
        elif name == "CONST":
            s = f"r{d} = {p.consts[a]}u;"
        elif name == "LEN":
            s = f"r{d} = n{a};"
        elif name == "LOAD":
            s = f"if (r{b} >= n{a}) goto oob; r{d} = a{a}[r{b}];"
        elif name in ("SLOAD", "SSTORE"):
            cell = f"sh[{offsets[a]}u + r{b}]"
            s = f"if (r{b} >= {p.shared[a]}u) goto oob; " + (f"r{d} = {cell};" if name == "SLOAD" else f"{cell} = r{d};")
        elif name == "BARRIER":
            s = f"resume = {pc + 1}; goto rendezvous;"
        elif name in WRITES:
            s = f"if (r{b} >= n{a}) goto oob; "
            s += _write(name, f"a{a}[r{b}]", f"r{d}", int(p.arrays[a] == "i32"))
        elif name in ("JMP", "JZ"):
            t = a | (b << 8)
            s = f"goto L{t};" if t > pc else f"{{ if (--budget < 0) goto spent; goto L{t}; }}"
            if name == "JZ":
                s = f"if (r{d} == 0u) " + s
        elif name == "RET":
            s = f"out[tid] = r{d}; {stop}"
        else:
            s = CSTMT[name]
            for key, v in (("R(d)", d), ("R(a)", a), ("R(b)", b)):
                s = s.replace(key, f"r{v}")
        lines.append((f"L{pc}: " if pc in targets else "  ") + s)
    lines += [f"oob: atomicMax(status, 1); {stop}", f"spent: atomicMax(status, 2); {stop}"]
    if resumes:
        lines += ["done: resume = 0;", "rendezvous: if (!__syncthreads_or(resume != 0)) return;",
                  "  switch (resume) {"]
        lines += [f"    case {pc}: goto L{pc};" for pc in resumes]
        lines += ["    default: goto rendezvous;", "  }"]
    lines.append("}")
    return "\n".join(lines)


def _single_entry_loops(p: Program):
    """True when every loop of the jump graph is entered at one place
    (T1-T2 reducibility). Compiled programs always are; NVIDIA's optimiser has
    miscompiled ones that are not, so those are loaded unoptimised."""
    succ, todo = {}, [0]
    while todo:
        pc = todo.pop()
        if pc not in succ:
            op, d, a, b = unpack(p.code[pc])
            name, t = NAMES[op], a | (b << 8)
            succ[pc] = {"RET": set(), "JMP": {t}, "JZ": {t, pc + 1}}.get(name, {pc + 1})
            todo += succ[pc]
    pred = {n: set() for n in succ}
    for n, nexts in succ.items():
        succ[n].discard(n)
        for m in nexts:
            pred[m].add(n)
    work = list(succ)
    while work:  # fold every node with one predecessor into it
        n = work.pop()
        if n == 0 or n not in succ or len(pred[n]) != 1:
            continue
        m, = pred.pop(n)
        succ[m].discard(n)
        for s in succ.pop(n):
            pred[s].discard(n)
            if s != m:
                succ[m].add(s)
                pred[s].add(m)
            work.append(s)
        work.append(m)
    return len(succ) == 1


class Runner:
    """Keeps GPU buffers. mode: 'rust' (direct PTX), 'native', or 'interp'.
    fast (mode 'rust' only): f32 results need not match the CPU bit for bit."""

    def __init__(self, gpu, program: Program, mode="rust", fast=False):
        self.gpu, self.p, self.mode = gpu, verify(program), mode
        if mode not in ("rust", "native", "interp"):
            raise ValueError(f"unknown backend: {mode}")
        self.grouped = grouped(program)
        if fast and mode != "rust":
            raise ValueError("fast arithmetic needs mode 'rust'")
        if mode == "rust":
            from .rust_core import translate as rust_translate
            ptx = rust_translate(program, int(gpu.arch.removeprefix("compute_")), fast)
            self.fn = gpu.load_ptx(ptx, "kernel", _single_entry_loops(program))
        elif mode == "native":
            # The barrier dispatch (switch) jumps into the middle of loops, so such kernels are never
            # single-entry; ptxas -O3 hung on a partial last group (tests/test_shared.py).
            has_barrier = any(unpack(w)[0] == CODE["BARRIER"] for w in program.code)
            self.fn = gpu.compile(translate(program), "kernel", _single_entry_loops(program) and not has_barrier)
        else:
            key = "_vm_shared" if self.grouped else "_vm"
            if not hasattr(gpu, key):
                setattr(gpu, key, gpu.compile(_interpreter_source(self.grouped), "vm"))
            self.fn = getattr(gpu, key)
            self.signed_slots = signed_slots(program)
            self.code = gpu.alloc(4 * len(program.code)).upload(np.array(program.code, np.uint32))
            constants = np.array(_vm_constants(program, self.grouped), np.uint32)
            self.consts = gpu.alloc(constants.nbytes).upload(constants)
        # The interpreter kernel is shared by every Runner of this card; the others belong to this one.
        self._own = None if mode == "interp" else self.fn
        self.status = gpu.alloc(4)
        self.table = gpu.alloc(8 * 8)
        self.lens = gpu.alloc(4 * 8)
        self.scalars = gpu.alloc(4 * 16)
        self._sent = {}  # argument buffer -> bytes it holds once queued work has run
        self._launches = None  # (first, last) launch number since reset_status
        self.stream = None  # None: the default queue; see fork()

    def fork(self, stream):
        """The same kernel with a queue and argument blocks of its own. Callers that run at the
        same time on different streams must not share the status word and argument blocks."""
        if self.mode != "rust":
            raise ValueError("only the direct PTX runner can be forked")
        twin = copy.copy(self)
        twin.status, twin.table, twin.lens, twin.scalars = (
            self.gpu.alloc(size) for size in (4, 8 * 8, 4 * 8, 4 * 16))
        twin._sent, twin._launches, twin.stream = {}, None, stream
        twin._own = None  # the kernel stays with the Runner it was forked from
        return twin

    def _send(self, buffer, values):
        """Upload an argument block only when it changed; repeated launches usually keep it."""
        data = values.tobytes()
        if self._sent.get(buffer) != data:
            buffer.upload_in_order(values, self.stream)
            self._sent[buffer] = data

    def _wait(self):
        if self.stream is None:
            self.gpu.sync()
        else:
            self.gpu.sync_stream(self.stream)

    def launch(self, n, out, scalars=(), arrays=(), chunk=None):
        """arrays: list of (Buffer, element count). Does not wait for completion
        unless split into chunks (used to stay under the display watchdog)."""
        gpu, p = self.gpu, self.p
        if len(scalars) != len(p.scalars) or len(arrays) != len(p.arrays):
            raise ValueError("wrong number of arguments")
        self._send(self.table, np.array([b.ptr.value for b, _ in arrays], np.uint64))
        self._send(self.lens, np.array([c for _, c in arrays], np.uint32))
        bits = [int(np.float32(v).view(np.uint32)) if t == "f32" else int(v) & 0xFFFFFFFF
                for t, v in zip(p.scalars, scalars)]
        self._send(self.scalars, np.array(bits, np.uint32))
        number = diagnostics.next_launch()
        self._launches = (number if self._launches is None else self._launches[0], number)
        step = chunk or n
        if self.grouped:  # a launch must start at a group boundary
            step = -(-step // GROUP) * GROUP
        for base in range(0, n, max(step, 1)):
            count = min(step, n - base)
            args = [out, self.status, self.table, self.lens, self.scalars, C.c_uint32(base), C.c_uint32(count)]
            if self.mode == "interp":
                args += [self.code, self.consts, C.c_uint32(len(p.scalars)),
                         C.c_uint32(p.n_regs), C.c_int32(p.budget), C.c_uint32(self.signed_slots)]
            gpu.launch(self.fn, count, args, block=GROUP, stream=self.stream)
            if chunk:
                self._wait()

    def close(self):
        """Free the argument buffers and unload the kernel. Close forks before their origin."""
        for buf in (self.status, self.table, self.lens, self.scalars,
                    getattr(self, "code", None), getattr(self, "consts", None)):
            if buf is not None:
                buf.free()
        if self._own is not None:  # after the frees, which wait for queued launches
            self.gpu.unload(self._own)
            self._own = None

    def reset_status(self):
        self.status.zero(self.stream)
        self._launches = None

    def check(self):
        """Wait, then raise the fault the status word holds. The fault carries the range of launch
        numbers queued since reset_status: it belongs to one of them."""
        self._wait()
        code = int(self.status.download(1, np.int32, self.stream)[0])
        if code:
            raise Fault(FAULTS.get(code, f"fault {code}"), launches=self._launches)

    def run(self, n, scalars=(), arrays=()):
        """Convenience: numpy uint32 arrays in, output array back (arrays updated in place)."""
        bufs = [(self.gpu.alloc(a.nbytes).upload(a), len(a)) for a in arrays]
        out = self.gpu.alloc(4 * n).zero()
        try:
            self.reset_status()
            self.launch(n, out, scalars, bufs)
            try:
                self.check()
            except Fault as fault:   # the caller's arrays are still the inputs: replay them
                raise diagnostics.annotate(fault, self.p, n, scalars, arrays,
                                           f"{self.gpu.label}/{self.mode}", self.gpu.name) from fault
            for a, (b, c) in zip(arrays, bufs):
                a[:] = b.download(c)
            return out.download(n)
        finally:
            for b, _ in bufs:
                b.free()
            out.free()
