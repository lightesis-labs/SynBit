"""Prototype: translate a SynBit program to C, compile it with gcc for this CPU, run it.

Three shapes of code from the same bytecode:
  scalar  one C function per thread, one thread at a time
  vector  8 threads at once in AVX2 registers; lanes that take different paths
          wait in `pc` and the lowest waiting block runs next
  ispc8, ispc16  8 or 16 threads at once, translated by Intel's ISPC (synbit/ispc_translate.py)
All keep the bounds checks and the loop budget, and use strict IEEE floats (no
fused multiply-add, no reordering). A fault is not reported by the native code:
the written arrays are restored and the run is repeated on SynBit's own CPU
backend, so the message and the partial data are the ordinary ones.

Not translated: shared memory and barriers (refused). Needs x86-64 with AVX2 and
gcc, and for the ispc modes the program `ispc` (or SYNBIT_ISPC); runs inside the bench/benchgame image (see README.md).
"""
import ctypes
import os
import subprocess
import tempfile
import time

import numpy as np

from synbit import ispc_translate as ispc
import synbit
from synbit.isa import ATOMICS, KINDS, NAMES, WRITES, grouped, unpack, verify

_interpret = synbit.run  # kept: run_bench.py points synbit.run at this module
# No SLP vectorizer: with it, gcc 12.2 -O3 miscompiles some generated vector code (check.py seed 1,
# program 108: -O1, -O2 and -O3 without this pass agree with the CPU backend).
CFLAGS = ["-O3", "-fno-tree-slp-vectorize", "-march=native", "-ffp-contract=off", "-fno-math-errno",
          "-fopenmp", "-shared", "-fPIC"]
MODES = ("scalar", "vector", *ispc.WIDTHS)

PRELUDE = r"""
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
typedef uint32_t u32;
static inline float b2f(u32 v) { float f; memcpy(&f, &v, 4); return f; }
static inline u32 f2b(float f) { u32 v; memcpy(&v, &f, 4); return v; }
static inline u32 idiv_floor(u32 a, u32 b) {
  int64_t x = (int32_t)a, y = (int32_t)b;
  if (!y) return 0;
  int64_t q = x / y;
  if (x % y && (x < 0) != (y < 0)) --q;
  return (u32)q;
}
static inline u32 imod_floor(u32 a, u32 b) {
  int64_t x = (int32_t)a, y = (int32_t)b;
  if (!y) return 0;
  int64_t m = x % y;
  if (m && (x < 0) != (y < 0)) m += y;
  return (u32)m;
}
static inline u32 udiv_0(u32 a, u32 b) { return b ? a / b : 0; }
static inline u32 umod_0(u32 a, u32 b) { return b ? a % b : 0; }
static inline u32 f2i(float f) { return f >= -2147483648.0f && f < 2147483648.0f ? (u32)(int32_t)f : 0; }
static inline u32 f2u(float f) { return f >= 0.0f && f < 4294967296.0f ? (u32)f : 0; }
static inline u32 fsqrt_c(u32 v) { float s = sqrtf(b2f(v)); return s != s ? 0x7FC00000u : f2b(s); }
"""

VECTOR_PRELUDE = r"""
typedef u32 V __attribute__((vector_size(32)));
typedef int32_t VI __attribute__((vector_size(32)));
typedef float VF __attribute__((vector_size(32)));
#define DONE 0xFFFFFFFFu
static inline V all(u32 x) { return (V){x, x, x, x, x, x, x, x}; }
static inline V sel(VI m, V a, V b) { return (V)_mm256_blendv_epi8((__m256i)b, (__m256i)a, (__m256i)m); }
static inline int any(VI m) { return !_mm256_testz_si256((__m256i)m, (__m256i)m); }
static inline u32 lowest(V v) {
  __m128i x = _mm_min_epu32(_mm256_castsi256_si128((__m256i)v), _mm256_extracti128_si256((__m256i)v, 1));
  x = _mm_min_epu32(x, _mm_shuffle_epi32(x, 0x4E));
  x = _mm_min_epu32(x, _mm_shuffle_epi32(x, 0xB1));
  return (u32)_mm_cvtsi128_si32(x);
}
static inline V vf2i(V a) {
  VF f = (VF)a;
  VI ok = (f >= -2147483648.0f) & (f < 2147483648.0f);
  return (V)_mm256_cvttps_epi32((__m256)f) & (V)ok;
}
static inline V vf2u(V a) { V r; for (int l = 0; l < 8; ++l) r[l] = f2u(b2f(a[l])); return r; }
static inline V vsqrt(V a) {
  VF s = (VF)_mm256_sqrt_ps((__m256)a);
  return sel(s != s, all(0x7FC00000u), (V)s);
}
#define PER_LANE(name) \
  static inline V v##name(V a, V b) { V r; for (int l = 0; l < 8; ++l) r[l] = name(a[l], b[l]); return r; }
PER_LANE(idiv_floor)
PER_LANE(imod_floor)
PER_LANE(udiv_0)
PER_LANE(umod_0)
"""

_DIVIDE = {"IDIV": "idiv_floor", "IMOD": "imod_floor", "UDIV": "udiv_0", "UMOD": "umod_0"}
_SCALAR = {
    "MOV": "{a}", "ADD": "{a} + {b}", "SUB": "{a} - {b}", "MUL": "{a} * {b}",
    **{name: helper + "({a}, {b})" for name, helper in _DIVIDE.items()},
    "FADD": "f2b(b2f({a}) + b2f({b}))", "FSUB": "f2b(b2f({a}) - b2f({b}))",
    "FMUL": "f2b(b2f({a}) * b2f({b}))", "FDIV": "f2b(b2f({a}) / b2f({b}))",
    "EQ": "{a} == {b}", "NE": "{a} != {b}",
    "ILT": "(int32_t){a} < (int32_t){b}", "ILE": "(int32_t){a} <= (int32_t){b}",
    "ULT": "{a} < {b}", "ULE": "{a} <= {b}",
    "FEQ": "b2f({a}) == b2f({b})", "FNE": "b2f({a}) != b2f({b})",
    "FLT": "b2f({a}) < b2f({b})", "FLE": "b2f({a}) <= b2f({b})",
    "AND": "{a} & {b}", "OR": "{a} | {b}", "XOR": "{a} ^ {b}",
    "SHL": "{a} << ({b} & 31)", "SHR": "{a} >> ({b} & 31)", "SAR": "(u32)((int32_t){a} >> ({b} & 31))",
    "NOT": "{a} == 0", "FNEG": "{a} ^ 0x80000000u",
    "I2F": "f2b((float)(int32_t){a})", "U2F": "f2b((float){a})",
    "F2I": "f2i(b2f({a}))", "F2U": "f2u(b2f({a}))", "SQRT": "fsqrt_c({a})",
}
_compare = "(V)({l} {op} {r}) & 1"
_VECTOR = {
    "MOV": "{a}", "ADD": "{a} + {b}", "SUB": "{a} - {b}", "MUL": "{a} * {b}",
    **{name: "v" + helper + "({a}, {b})" for name, helper in _DIVIDE.items()},
    **{name: "(V)((VF){a} %s (VF){b})" % op for name, op in zip(("FADD", "FSUB", "FMUL", "FDIV"), "+-*/")},
    **{name: _compare.format(l="{a}", op=op, r="{b}") for name, op in
       (("EQ", "=="), ("NE", "!="), ("ULT", "<"), ("ULE", "<="))},
    **{name: _compare.format(l="(VI){a}", op=op, r="(VI){b}") for name, op in (("ILT", "<"), ("ILE", "<="))},
    **{name: _compare.format(l="(VF){a}", op=op, r="(VF){b}") for name, op in
       (("FEQ", "=="), ("FNE", "!="), ("FLT", "<"), ("FLE", "<="))},
    "AND": "{a} & {b}", "OR": "{a} | {b}", "XOR": "{a} ^ {b}",
    "SHL": "{a} << ({b} & 31)", "SHR": "{a} >> ({b} & 31)", "SAR": "(V)((VI){a} >> (VI)({b} & 31))",
    "NOT": "(V)({a} == 0) & 1", "FNEG": "{a} ^ 0x80000000u",
    "I2F": "(V)__builtin_convertvector((VI){a}, VF)", "U2F": "(V)__builtin_convertvector({a}, VF)",
    "F2I": "vf2i({a})", "F2U": "vf2u({a})", "SQRT": "vsqrt({a})",
}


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


def _reads(word):
    op, d, a, b = unpack(word)
    name, kinds = NAMES[op], KINDS[op]
    used = [value for kind, value in zip(kinds[1:], (a, b)) if kind == "r"]
    if name in ("JZ", "RET", *WRITES):
        used.append(d)
    return used


def _written_register(word):
    op, d, _, _ = unpack(word)
    return None if NAMES[op] in ("NOP", "JMP", "JZ", "RET", "BARRIER", "SSTORE", *WRITES) else d


def _blocks(p):
    """Basic blocks as {leader pc: range of pcs}."""
    leaders = {0}
    for pc, word in enumerate(p.code):
        op, _, a, b = unpack(word)
        if NAMES[op] in ("JMP", "JZ"):
            leaders.add(a | (b << 8))
        if NAMES[op] in ("JMP", "JZ", "RET"):
            leaders.add(pc + 1)
    starts = sorted(x for x in leaders if x < len(p.code))
    return {start: range(start, end) for start, end in zip(starts, starts[1:] + [len(p.code)])}


def _constants(p, blocks):
    """Registers set once, by a CONST of the entry block, and not read before it."""
    writers = {}
    for pc, word in enumerate(p.code):
        d = _written_register(word)
        if d is not None:
            writers.setdefault(d, []).append(pc)
    fixed, early = {}, set()
    for pc in blocks[0]:
        word = p.code[pc]
        early.update(_reads(word))
        op, d, a, _ = unpack(word)
        if NAMES[op] == "CONST" and writers[d] == [pc] and d not in early:
            fixed[d] = p.consts[a]
    return fixed


def _shared_between_blocks(p, blocks):
    """Registers some block reads before writing: a lane's value must survive other lanes' blocks."""
    needed = set()
    for pcs in blocks.values():
        local = set()
        for pc in pcs:
            needed.update(r for r in _reads(p.code[pc]) if r not in local)
            d = _written_register(p.code[pc])
            if d is not None:
                local.add(d)
    return needed


def _scalar_thread(p):
    blocks = _blocks(p)
    fixed = _constants(p, blocks)
    lines = ["static int thread(u32 tid, const u32 *s, u32 *const *mem, const u32 *len, u32 *out) {"]
    for r in range(p.n_regs):
        start = "tid" if r == 0 else f"s[{r - 1}]" if r <= len(p.scalars) else "0"
        lines.append(f"  u32 r{r} = {f'{fixed[r]}u' if r in fixed else start};")
    lines.append(f"  u32 budget = {p.budget}u; (void)budget;")
    for pc, word in enumerate(p.code):
        op, d, a, b = unpack(word)
        name, kinds = NAMES[op], KINDS[op]
        if pc in blocks:
            lines.append(f"B{pc}:;")
        if name == "NOP" or (name == "CONST" and d in fixed):
            continue
        if name in _SCALAR:
            args = {key: f"r{v}" for key, kind, v in (("a", kinds[1], a), ("b", kinds[2], b)) if kind == "r"}
            lines.append(f"  r{d} = {_SCALAR[name].format(**args)};")
        elif name == "CONST":
            lines.append(f"  r{d} = {p.consts[a]}u;")
        elif name == "LEN":
            lines.append(f"  r{d} = len[{a}];")
        elif name in ("LOAD", *WRITES):
            lines.append(f"  {{ u32 i = r{b}; if (i >= len[{a}]) return 1; {_access(p, name, a, f'r{d}', 'i')} }}")
        elif name in ("JMP", "JZ"):
            target = a | (b << 8)
            spend = "if (!budget--) return 1; " if target <= pc else ""
            jump = f"{{ {spend}goto B{target}; }}"
            lines.append(f"  {jump}" if name == "JMP" else f"  if (!r{d}) {jump}")
        elif name == "RET":
            lines.append(f"  out[tid] = r{d}; return 0;")
        else:
            raise ValueError(f"not translated: {name}")
    lines.append("}")
    lines.append("""static int span(u32 first, u32 end, const u32 *s, u32 *const *mem, const u32 *len, u32 *out) {
  for (u32 t = first; t < end; ++t) if (thread(t, s, mem, len, out)) return 1;
  return 0;
}""")
    return "\n".join(lines)


def _access(p, name, slot, reg, index):
    """One checked array access of one thread; `reg` is the value register, `index` in range."""
    cell = f"mem[{slot}][{index}]"
    if name == "LOAD":
        return f"{reg} = {cell};"
    if name == "STORE":
        return f"{cell} = {reg};"
    if name == "ATOMIC_ADD":
        return f"{cell} += {reg};"
    less = "<" if name == "ATOMIC_MIN" else ">"
    kind = "int32_t" if p.arrays[slot] == "i32" else "u32"
    return f"if (({kind}){reg} {less} ({kind}){cell}) {cell} = {reg};"


def _go_to(mask, target):
    """Continue at block `target` with the lanes of `mask`: straight there (taking along lanes that
    wait at it) unless some other lane waits at a lower pc, which the dispatcher must run first."""
    return (f"{{ VI others = alive & ~({mask}); if (!any(others & (VI)(pc < all({target})))) "
            f"{{ m = ({mask}) | (others & (VI)(pc == all({target}))); goto B{target}; }} }} "
            f"pc = sel({mask}, all({target}), pc); goto next;")


def _spend(mask):
    return f"if (any({mask} & (budget == 0))) return 1; budget += (V){mask}; "


def _vector_batch(p):
    blocks = _blocks(p)
    fixed = _constants(p, blocks)
    keep = _shared_between_blocks(p, blocks)
    lines = ["static int batch(u32 first, u32 count, const u32 *s, u32 *const *mem, const u32 *len, u32 *out) {",
             "  VI alive = (VI)((V){0, 1, 2, 3, 4, 5, 6, 7} < all(count)), m = alive;",
             "  V pc = sel(alive, all(0), all(DONE)), budget = all(%du); (void)budget;" % p.budget]
    for r in range(p.n_regs):
        start = "all(first) + (V){0, 1, 2, 3, 4, 5, 6, 7}" if r == 0 else \
            f"all(s[{r - 1}])" if r <= len(p.scalars) else "all(0)"
        lines.append(f"  V r{r} = {f'all({fixed[r]}u)' if r in fixed else start};")
    lines.append("  goto B0;")
    lines.append("next: {")
    lines.append("    u32 cur = lowest(pc);")
    lines.append("    m = (VI)(pc == all(cur));")
    lines.append("    switch (cur) {")
    lines += [f"      case {start}: goto B{start};" for start in blocks]
    lines.append("      default: return 0;")
    lines.append("    }")
    lines.append("  }")
    for start, pcs in blocks.items():
        lines.append(f"B{start}:;")
        for pc in pcs:
            op, d, a, b = unpack(p.code[pc])
            name, kinds = NAMES[op], KINDS[op]
            if name == "NOP" or (name == "CONST" and d in fixed):
                continue
            put = (lambda e: f"  r{d} = sel(m, {e}, r{d});") if d in keep else (lambda e: f"  r{d} = {e};")
            if name in _VECTOR:
                args = {key: f"r{v}" for key, kind, v in (("a", kinds[1], a), ("b", kinds[2], b)) if kind == "r"}
                expr = _VECTOR[name].format(**args)
                if name in _DIVIDE and fixed.get(b) not in (None, 0, 0xFFFFFFFF):
                    expr = _divide_by_constant(name, f"r{a}", fixed[b])
                lines.append(put(expr))
            elif name == "CONST":
                lines.append(put(f"all({p.consts[a]}u)"))
            elif name == "LEN":
                lines.append(put(f"all(len[{a}])"))
            elif name == "LOAD":  # masked gather: indices are checked, and below 2^31 (see run)
                lines.append(f"  {{ V i = r{b}; if (any(m & (VI)(i >= all(len[{a}])))) return 1;")
                lines.append(f"    r{d} = (V)_mm256_mask_i32gather_epi32((__m256i)r{d}, (const int *)mem[{a}], "
                             "(__m256i)i, (__m256i)m, 4); }")
            elif name in WRITES:
                lines.append(f"  {{ V i = r{b}; if (any(m & (VI)(i >= all(len[{a}])))) return 1; V v = r{d};")
                lines.append(f"    for (int l = 0; l < 8; ++l) if (m[l]) {{ {_access(p, name, a, 'v[l]', 'i[l]')} }} }}")
            elif name == "JMP":
                target = a | (b << 8)
                lines.append(f"  {_spend('m') if target <= pc else ''}{_go_to('m', target)}")
            elif name == "JZ":
                target = a | (b << 8)
                spend = _spend("z") if target <= pc else ""
                lines.append(f"  {{ VI z = m & (VI)(r{d} == 0), nz = m & ~z;")
                lines.append(f"    if (!any(z)) {{ {_go_to('m', pc + 1)} }}")
                lines.append(f"    {spend}if (!any(nz)) {{ {_go_to('m', target)} }}")
                lines.append(f"    pc = sel(z, all({target}), pc); {_go_to('nz', pc + 1)} }}")
            elif name == "RET":
                lines.append(f"  for (int l = 0; l < 8; ++l) if (m[l]) out[first + l] = r{d}[l];")
                lines.append("  alive &= ~m; pc = sel(m, all(DONE), pc); goto next;")
            else:
                raise ValueError(f"not translated: {name}")
        if NAMES[p.code[pcs[-1]] & 255] not in ("JMP", "JZ", "RET"):
            lines.append(f"  {_go_to('m', pcs[-1] + 1)}")
    lines.append("}")
    lines.append("""static int span(u32 first, u32 end, const u32 *s, u32 *const *mem, const u32 *len, u32 *out) {
  for (u32 t = first; t < end; t += 8)
    if (batch(t, end - t < 8 ? end - t : 8, s, mem, len, out)) return 1;
  return 0;
}""")
    return "\n".join(lines)


def _divide_by_constant(name, a, b):
    """Division whose divisor is known and neither 0 nor -1: stays in vector registers."""
    if name == "UDIV":
        return f"{a} / {b}u"
    if name == "UMOD":
        return f"{a} % {b}u"
    y = b - (1 << 32) if b >> 31 else b
    low = f"((VI){a} % ({y}))"
    wrong = f"({low} != 0) & (({low} < 0) != {'-1' if y < 0 else '0'})"
    if name == "IDIV":
        return f"(V)((VI){a} / ({y}) + ({wrong}))"
    return f"(V)({low} + (({wrong}) & ({y})))"


ENTRY = r"""
int synbit_native(u32 n, const u32 *s, u32 *const *mem, const u32 *len, u32 *out, int workers) {
  int failed = 0;
  u32 chunk = n / ((u32)workers * 64u);
  chunk = (chunk + 8u) & ~7u;
  long chunks = (long)(((uint64_t)n + chunk - 1) / chunk);
  #pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
  for (long c = 0; c < chunks; ++c) {
    int stop;
    #pragma omp atomic read
    stop = failed;
    if (stop) continue;
    u32 first = (u32)c * chunk;
    u32 end = n - first < chunk ? n : first + chunk;
    if (span(first, end, s, mem, len, out)) {
      #pragma omp atomic write
      failed = 1;
    }
  }
  return failed;
}
"""


def translate(p, mode):
    """(C source, ISPC source or None) of the program; modes that run threads together need independent ones."""
    verify(p)
    if grouped(p):
        raise ValueError("shared memory and barriers are not translated by this prototype")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode in ispc.WIDTHS:
        if not independent(p):
            raise ValueError("ispc modes need independent threads; use scalar")
        return ISPC_PRELUDE + ENTRY, ispc.translate(p)
    if mode == "vector":
        if not independent(p):
            raise ValueError("vector mode needs independent threads; use scalar")
        return PRELUDE + VECTOR_PRELUDE + _vector_batch(p) + ENTRY, None
    return PRELUDE + _scalar_thread(p) + ENTRY, None


ISPC_PRELUDE = """
#include <stdint.h>
typedef uint32_t u32;
int span(u32 first, u32 end, const u32 *s, u32 *const *mem, const u32 *len, u32 *out);
"""
_loaded = {}
compile_seconds = 0.0
false_alarms = 0  # ispc runs repeated on the CPU backend although no thread faulted


def build(p, mode):
    """Compile (once per process and source) and return the C entry point."""
    global compile_seconds
    source = translate(p, mode)
    key = (mode, source)  # the two ispc widths share one source
    if key not in _loaded:
        begin = time.perf_counter()
        with tempfile.TemporaryDirectory() as work:
            c_file, library = os.path.join(work, "kernel.c"), os.path.join(work, "kernel.so")
            with open(c_file, "w") as f:
                f.write(source[0])
            objects = []
            if source[1] is not None:
                ispc_file, objects = os.path.join(work, "kernel.ispc"), [os.path.join(work, "kernel_ispc.o")]
                with open(ispc_file, "w") as f:
                    f.write(source[1])
                subprocess.run([os.environ.get("SYNBIT_ISPC", "ispc"), *ispc.FLAGS, "--cpu=haswell", "--pic",
                                f"--target={ispc.WIDTHS[mode]}", ispc_file, "-o", *objects], check=True)
            subprocess.run(["gcc", *CFLAGS, c_file, *objects, "-o", library, "-lm"], check=True)
            entry = ctypes.CDLL(library).synbit_native
        entry.restype = ctypes.c_int
        entry.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                          ctypes.c_void_p, ctypes.c_int]
        _loaded[key] = entry
        compile_seconds += time.perf_counter() - begin
    return _loaded[key]


def run(p, n, scalars=(), arrays=(), backend=None, mode="vector"):
    """Like synbit.run for uint32 arrays. `backend` is accepted and ignored."""
    if len(scalars) != len(p.scalars) or len(arrays) != len(p.arrays):
        raise ValueError("wrong number of arguments")
    written = sorted({(w >> 16) & 255 for w in p.code if NAMES[w & 255] in WRITES})
    for slot in written:
        if any(np.shares_memory(arrays[slot], other) for i, other in enumerate(arrays) if i != slot):
            raise ValueError("array arguments overlap")
    if any(a.dtype != np.uint32 or not a.flags.c_contiguous for a in arrays):
        raise ValueError("arrays must be contiguous uint32")
    if any(len(a) > 0x7FFFFFFF for a in arrays):
        raise ValueError("arrays above 2^31 words are not supported by this prototype")
    parallel = independent(p)
    if not parallel:
        mode = "scalar"
    elif mode in ispc.WIDTHS:
        try:
            ispc.tree(p)
        except ispc.Unstructured:
            mode = "scalar"
    entry = build(p, mode)
    words = np.array([np.float32(v).view(np.uint32) if kind == "f32" else int(v) & 0xFFFFFFFF
                      for kind, v in zip(p.scalars, scalars)], np.uint32)
    lengths = np.array([len(a) for a in arrays], np.uint32)
    pointers = (ctypes.c_void_p * max(1, len(arrays)))(*[a.ctypes.data for a in arrays])
    out = np.zeros(n, np.uint32)
    saved = [arrays[slot].copy() for slot in written]
    configured = os.environ.get("SYNBIT_CPU_THREADS")
    workers = (int(configured) if configured else len(os.sched_getaffinity(0))) if parallel else 1
    if not entry(n, words.ctypes.data, pointers, lengths.ctypes.data, out.ctypes.data, workers):
        return out
    for slot, before in zip(written, saved):
        arrays[slot][:] = before
    result = _interpret(p, n, scalars=scalars, arrays=arrays, backend="cpu")  # raises the ordinary fault
    if mode in ispc.WIDTHS:
        global false_alarms
        false_alarms += 1
        return result  # its jump budget belongs to a whole group of threads and can run out early
    raise RuntimeError("native code faulted but the CPU backend did not: translator bug")
