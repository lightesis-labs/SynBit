"""Instruction set, program container and verifier.

The C semantics below are the single definition used by both GPU back ends
(interpreter and translator); synbit/cpu_ref.py re-implements them
independently so the two can be checked against each other.
"""
from dataclasses import dataclass, field

# Registers: a program with up to LEGACY_REGS registers is written in the older formats;
# one that needs more is written as format v6, up to MAX_REGS (an instruction names a
# register with 8 bits).
LEGACY_REGS = 64
MAX_REGS = 256
MAX_ARRAYS = 8
MAX_SCALARS = 16
# Shared memory (bitmap v5): up to 8 arrays of 32-bit words per group, 16 KiB in total
# (the smallest work-group memory every Vulkan device must offer). A group is 256
# threads: thread t belongs to group t // 256 and starts with all shared words zero.
MAX_SHARED = 8
MAX_SHARED_WORDS = 4096
GROUP = 256

# name -> (opcode, operand kinds for d/a/b, C statement)
# kinds: r=register, k=constant index, s=array slot, h=shared array slot,
#        t=jump target (a|b<<8), -=unused
_OPS = [
    ("NOP",   "---", ""),
    ("CONST", "rk-", ""),
    ("MOV",   "rr-", "R(d) = R(a);"),
    ("ADD",   "rrr", "R(d) = R(a) + R(b);"),
    ("SUB",   "rrr", "R(d) = R(a) - R(b);"),
    ("MUL",   "rrr", "R(d) = R(a) * R(b);"),
    ("IDIV",  "rrr", "R(d) = idiv_floor(R(a), R(b));"),
    ("IMOD",  "rrr", "R(d) = imod_floor(R(a), R(b));"),
    ("UDIV",  "rrr", "R(d) = R(b) ? R(a) / R(b) : 0u;"),
    ("UMOD",  "rrr", "R(d) = R(b) ? R(a) % R(b) : 0u;"),
    ("FADD",  "rrr", "R(d) = f2b(b2f(R(a)) + b2f(R(b)));"),
    ("FSUB",  "rrr", "R(d) = f2b(b2f(R(a)) - b2f(R(b)));"),
    ("FMUL",  "rrr", "R(d) = f2b(b2f(R(a)) * b2f(R(b)));"),
    ("FDIV",  "rrr", "R(d) = f2b(b2f(R(a)) / b2f(R(b)));"),
    ("EQ",    "rrr", "R(d) = R(a) == R(b);"),
    ("NE",    "rrr", "R(d) = R(a) != R(b);"),
    ("ILT",   "rrr", "R(d) = (int)R(a) < (int)R(b);"),
    ("ILE",   "rrr", "R(d) = (int)R(a) <= (int)R(b);"),
    ("ULT",   "rrr", "R(d) = R(a) < R(b);"),
    ("ULE",   "rrr", "R(d) = R(a) <= R(b);"),
    ("FEQ",   "rrr", "R(d) = b2f(R(a)) == b2f(R(b));"),
    ("FNE",   "rrr", "R(d) = b2f(R(a)) != b2f(R(b));"),
    ("FLT",   "rrr", "R(d) = b2f(R(a)) < b2f(R(b));"),
    ("FLE",   "rrr", "R(d) = b2f(R(a)) <= b2f(R(b));"),
    ("AND",   "rrr", "R(d) = R(a) & R(b);"),
    ("OR",    "rrr", "R(d) = R(a) | R(b);"),
    ("XOR",   "rrr", "R(d) = R(a) ^ R(b);"),
    ("SHL",   "rrr", "R(d) = R(a) << (R(b) & 31u);"),
    ("SHR",   "rrr", "R(d) = R(a) >> (R(b) & 31u);"),
    ("SAR",   "rrr", "R(d) = (unsigned)((int)R(a) >> (R(b) & 31u));"),
    ("NOT",   "rr-", "R(d) = R(a) == 0u;"),
    ("FNEG",  "rr-", "R(d) = R(a) ^ 0x80000000u;"),
    ("I2F",   "rr-", "R(d) = f2b((float)(int)R(a));"),
    ("U2F",   "rr-", "R(d) = f2b((float)R(a));"),
    ("F2I",   "rr-", "R(d) = f2i(b2f(R(a)));"),
    ("F2U",   "rr-", "R(d) = f2u(b2f(R(a)));"),
    ("LEN",   "rs-", "R(d) = lens[A_SLOT];"),
    ("LOAD",  "rsr", ""),
    ("STORE", "rsr", ""),   # d = value register, a = slot, b = index register
    ("JMP",   "-t",  ""),
    ("JZ",    "rt",  ""),
    ("RET",   "r--", ""),
    ("ATOMIC_ADD", "rsr", ""),
    ("ATOMIC_MIN", "rsr", ""),
    ("ATOMIC_MAX", "rsr", ""),
    ("SQRT",  "rr-", "R(d) = fsqrt_c(R(a));"),  # bitmap v4
    ("SLOAD",  "rhr", ""),  # bitmap v5: d = shared[a][R(b)]
    ("SSTORE", "rhr", ""),  # bitmap v5: shared[a][R(b)] = d
    ("BARRIER", "---", ""),  # bitmap v5: wait for the threads of the group that have not ended
    ("POPC", "rr-", "R(d) = (u32)__popc(R(a));"),  # bitmap v7: number of set bits
    ("DP4A", "rrr", "R(d) = dp4a_c(R(a), R(b));"),  # bitmap v7: dot product of 4 signed bytes
]

NAMES = [o[0] for o in _OPS]
CODE = {name: i for i, name in enumerate(NAMES)}
ATOMICS = frozenset(("ATOMIC_ADD", "ATOMIC_MIN", "ATOMIC_MAX"))
WRITES = ATOMICS | {"STORE"}
SHARED_OPS = frozenset(("SLOAD", "SSTORE", "BARRIER"))
KINDS = {i: (o[1] if len(o[1]) == 3 else o[1] + "t") for i, o in enumerate(_OPS)}
CSTMT = {o[0]: o[2] for o in _OPS}

C_HELPERS = r"""
typedef unsigned int u32;
__device__ __forceinline__ float b2f(u32 v) { return __uint_as_float(v); }
__device__ __forceinline__ u32 f2b(float v) { return __float_as_uint(v); }
__device__ __forceinline__ u32 idiv_floor(u32 ua, u32 ub) {
  int a = (int)ua, b = (int)ub;
  if (b == 0) return 0u;
  if (b == -1) return 0u - ua;
  int q = a / b;
  if ((a % b) != 0 && ((a < 0) != (b < 0))) --q;
  return (u32)q;
}
__device__ __forceinline__ u32 imod_floor(u32 ua, u32 ub) {
  int a = (int)ua, b = (int)ub;
  if (b == 0 || b == -1) return 0u;
  int m = a % b;
  if (m != 0 && ((m < 0) != (b < 0))) m += b;
  return (u32)m;
}
__device__ __forceinline__ u32 f2i(float f) {
  return (f >= -2147483648.0f && f < 2147483648.0f) ? (u32)(int)f : 0u;
}
__device__ __forceinline__ u32 fsqrt_c(u32 v) {
  // IEEE round-to-nearest square root; negative or NaN input gives one quiet NaN.
  float s = __fsqrt_rn(b2f(v));
  return s != s ? 0x7FC00000u : f2b(s);
}
__device__ __forceinline__ u32 f2u(float f) {
  return (f >= 0.0f && f < 4294967296.0f) ? (u32)f : 0u;
}
__device__ __forceinline__ u32 dp4a_c(u32 a, u32 b) {
#if __CUDA_ARCH__ >= 610
  int sum;
  asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(sum) : "r"(a), "r"(b), "r"(0));
  return (u32)sum;
#else
  int sum = 0;
  for (int k = 0; k < 32; k += 8) sum += (int)(signed char)(a >> k) * (int)(signed char)(b >> k);
  return (u32)sum;
#endif
}
"""


@dataclass
class Program:
    code: list            # 32-bit instruction words
    consts: list          # 32-bit constant words
    n_regs: int
    scalars: list         # types of scalar arguments, in order ('i32'/'u32'/'f32')
    arrays: list          # element types of array arguments, in order
    returns: str          # 'i32'/'u32'/'f32'/'none'
    budget: int = 1 << 24  # max backward jumps per thread
    scalar_names: list = field(default_factory=list)  # not stored in the bitmap
    array_names: list = field(default_factory=list)   # not stored in the bitmap
    shared: list = field(default_factory=list)  # word count of each shared array (bitmap v5)


def grouped(p: Program):
    """True when threads must run in groups of GROUP (shared memory or barriers)."""
    return bool(p.shared) or any(NAMES[w & 255] in SHARED_OPS for w in p.code if (w & 255) < len(NAMES))


def pack(op, d=0, a=0, b=0):
    return CODE[op] | (d << 8) | (a << 16) | (b << 24)


def unpack(word):
    return word & 255, (word >> 8) & 255, (word >> 16) & 255, (word >> 24) & 255


class VerifyError(ValueError):
    pass


def verify(p: Program):
    """Reject anything that could index outside registers, constants, slots or code."""
    n = len(p.code)
    if not 0 < n < 65536:
        raise VerifyError("bad code size")
    if not 1 + len(p.scalars) <= p.n_regs <= MAX_REGS:
        raise VerifyError("bad register count")
    if len(p.scalars) > MAX_SCALARS or len(p.arrays) > MAX_ARRAYS:
        raise VerifyError("too many arguments")
    types = ("i32", "u32", "f32")
    if any(t not in types for t in (*p.scalars, *p.arrays)) or p.returns not in (*types, "none"):
        raise VerifyError("bad argument or return type")
    shared = list(p.shared)
    if len(shared) > MAX_SHARED or any(type(w) is not int or not 0 < w <= MAX_SHARED_WORDS for w in shared) \
            or sum(shared) > MAX_SHARED_WORDS:
        raise VerifyError(f"shared memory: at most {MAX_SHARED} arrays, {MAX_SHARED_WORDS} words in total")
    if not 0 <= p.budget < 1 << 31:
        raise VerifyError("loop budget exceeds signed 32-bit range")
    for pc, word in enumerate(p.code):
        op, d, a, b = unpack(word)
        if op >= len(NAMES):
            raise VerifyError(f"pc {pc}: unknown opcode {op}")
        kinds = KINDS[op]
        fields = [(kinds[0], d)]
        if "t" in kinds[1:]:
            fields.append(("t", a | (b << 8)))
        else:
            fields += [(kinds[1], a), (kinds[2], b)]
        for kind, v in fields:
            limit = {"r": p.n_regs, "k": len(p.consts), "s": len(p.arrays), "h": len(shared),
                     "t": n, "-": 1}[kind]
            if v >= limit:
                raise VerifyError(f"pc {pc}: {NAMES[op]} operand out of range")
        if NAMES[op] in ATOMICS and p.arrays[a] == "f32":
            raise VerifyError(f"pc {pc}: atomic requires an integer array")
    if NAMES[p.code[-1] & 255] not in ("RET", "JMP"):
        raise VerifyError("code can run past its end")
    return p
