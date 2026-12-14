"""Slow, independent CPU implementation of the instruction set, used as a check."""
import math

import numpy as np

from .isa import GROUP, NAMES, WRITES, Program, grouped, unpack, verify

M = 0xFFFFFFFF


# Fault codes the backends write to their status word, and the names every backend reports.
FAULTS = {1: "index out of bounds", 2: "loop budget exhausted"}


class Fault(RuntimeError):
    """A thread broke a rule. `thread` and `pc` say where, when the run knows it;
    `bundle` is the saved replay file, when one was written; `launches` is the (first, last)
    launch number a runner had queued when the fault was found (launches are asynchronous,
    so the fault belongs to one of them)."""

    def __init__(self, message, thread=None, pc=None, bundle=None, launches=None):
        super().__init__(message)
        self.thread, self.pc, self.bundle, self.launches = thread, pc, bundle, launches


def _s(x):
    return x - (1 << 32) if x & 0x80000000 else x


def _f(x):
    return np.uint32(x).view(np.float32)


def _b(f):
    return int(np.float32(f).view(np.uint32))


def _arithmetic(value):
    """Bits of an add, subtract, multiply or divide result: every NaN is 0x7FFFFFFF, the
    one NVIDIA cards produce."""
    return 0x7FFFFFFF if value != value else _b(value)


def _sqrt(a):
    """Correctly rounded f32 square root, computed independently of the f32 hardware:
    a f64 square root rounded once more to f32 is exact for sqrt (53 >= 2*24 + 2 bits).
    Negative (not -0.0) or NaN input gives the quiet NaN 0x7FC00000 on every backend."""
    x = float(_f(a))
    if x != x or (x < 0.0):
        return 0x7FC00000
    return _b(np.float32(math.sqrt(x)))


def _dp4a(a, b):
    """Dot product of the four signed bytes of two words."""
    pairs = zip(a.to_bytes(4, "little"), b.to_bytes(4, "little"))
    return sum((x - 256 * (x > 127)) * (y - 256 * (y > 127)) for x, y in pairs)


_BIN = {
    "DP4A": lambda a, b: _dp4a(int(a), int(b)),
    "ADD": lambda a, b: a + b, "SUB": lambda a, b: a - b, "MUL": lambda a, b: a * b,
    "IDIV": lambda a, b: _s(a) // _s(b) if b else 0,
    "IMOD": lambda a, b: _s(a) % _s(b) if b else 0,
    "UDIV": lambda a, b: a // b if b else 0, "UMOD": lambda a, b: a % b if b else 0,
    "FADD": lambda a, b: _arithmetic(_f(a) + _f(b)), "FSUB": lambda a, b: _arithmetic(_f(a) - _f(b)),
    "FMUL": lambda a, b: _arithmetic(_f(a) * _f(b)), "FDIV": lambda a, b: _arithmetic(_f(a) / _f(b)),
    "EQ": lambda a, b: a == b, "NE": lambda a, b: a != b,
    "ILT": lambda a, b: _s(a) < _s(b), "ILE": lambda a, b: _s(a) <= _s(b),
    "ULT": lambda a, b: a < b, "ULE": lambda a, b: a <= b,
    "FEQ": lambda a, b: _f(a) == _f(b), "FNE": lambda a, b: _f(a) != _f(b),
    "FLT": lambda a, b: _f(a) < _f(b), "FLE": lambda a, b: _f(a) <= _f(b),
    "AND": lambda a, b: a & b, "OR": lambda a, b: a | b, "XOR": lambda a, b: a ^ b,
    "SHL": lambda a, b: a << (b & 31), "SHR": lambda a, b: a >> (b & 31),
    "SAR": lambda a, b: _s(a) >> (b & 31),
}
_UN = {
    "MOV": lambda a: a, "NOT": lambda a: a == 0, "FNEG": lambda a: a ^ 0x80000000,
    "I2F": lambda a: _b(np.float32(_s(a))), "U2F": lambda a: _b(np.float32(a)),
    "F2I": lambda a: int(_f(a)) if -2.0**31 <= float(_f(a)) < 2.0**31 else 0,
    "F2U": lambda a: int(_f(a)) if 0 <= float(_f(a)) < 2.0**32 else 0,
    "SQRT": _sqrt,
    "POPC": lambda a: bin(int(a)).count("1"),
}


def run(p: Program, n, scalars=(), arrays=(), *, on_access=None, on_step=None, threads=None):
    """Run threads 0..n-1 one after another. `arrays` are uint32 numpy arrays.

    on_step(thread, pc, name, registers) is called before each instruction;
    `threads` limits the run to those thread ids (the answers of the others stay 0).

    Programs with shared memory or barriers run in groups of GROUP threads
    (thread t is in group t // GROUP; the last group may be smaller). Each group
    starts with its shared arrays all zero. Its threads run in order, each until
    its next BARRIER or its end; when every thread of the group that has not
    ended waits at a barrier, they all go on. A thread that has ended does not
    hold up a barrier. on_access gets ("shared", slot, group, phase) as the slot
    of a shared access, where phase counts the barriers the group has passed.
    """
    verify(p)
    out = np.zeros(n, dtype=np.uint32)
    with np.errstate(all="ignore"):
        scalars = [_b(v) if kind == "f32" else int(v) & M for kind, v in zip(p.scalars, scalars)]

        def start(t):
            r = [0] * p.n_regs
            r[0] = t
            r[1:1 + len(scalars)] = scalars
            return [r, 0, p.budget]

        if not grouped(p):
            for t in (range(n) if threads is None else threads):
                _go(p, t, start(t), arrays, None, out, on_access, on_step)
            return out
        wanted = range(n) if threads is None else sorted(set(threads))
        for group in sorted({t // GROUP for t in wanted}):
            members = range(group * GROUP, min(n, (group + 1) * GROUP))
            shared = [[0] * size for size in p.shared]
            running = {t: start(t) for t in members}
            phase = 0
            while running:
                for t in list(running):
                    where = ("shared", group, phase)
                    if _go(p, t, running[t], arrays, (shared, where), out, on_access, on_step):
                        del running[t]
                phase += 1
        if threads is not None:
            keep = np.zeros(n, dtype=bool)
            keep[list(wanted)] = True
            out[~keep] = 0
    return out


def _go(p, t, state, arrays, shared, out, on_access, on_step):
    """Run thread t from `state` ([registers, pc, budget], updated in place) until it ends
    (returns True) or reaches a BARRIER (returns False, with pc after the barrier)."""
    r, pc, budget = state
    while True:
        op, d, a, b = unpack(p.code[pc])
        name, here, pc = NAMES[op], pc, pc + 1
        if on_step is not None:
            on_step(t, here, name, r)
        if name in _BIN:
            r[d] = int(_BIN[name](r[a], r[b])) & M
        elif name in _UN:
            r[d] = int(_UN[name](r[a])) & M
        elif name == "CONST":
            r[d] = p.consts[a]
        elif name == "LEN":
            r[d] = len(arrays[a])
        elif name == "LOAD" or name in WRITES:
            index = r[b]
            if index >= len(arrays[a]):
                raise Fault(f"index out of bounds at pc {here}", t, here)
            if name == "LOAD":
                r[d] = int(arrays[a][index])
            elif name == "STORE":
                arrays[a][index] = r[d]
            else:
                old = int(arrays[a][index])
                if name == "ATOMIC_ADD":
                    arrays[a][index] = (old + r[d]) & M
                else:
                    choose = min if name == "ATOMIC_MIN" else max
                    key = _s if p.arrays[a] == "i32" else None
                    arrays[a][index] = choose(old, r[d], key=key)
            if on_access is not None:
                on_access(t, here, name, a, index, r[d])
        elif name in ("SLOAD", "SSTORE"):
            cells, (kind, group, phase) = shared
            index = r[b]
            if index >= len(cells[a]):
                raise Fault(f"index out of bounds at pc {here}", t, here)
            if name == "SLOAD":
                r[d] = cells[a][index]
            else:
                cells[a][index] = r[d]
            if on_access is not None:
                on_access(t, here, name, (kind, a, group, phase), index, r[d])
        elif name == "BARRIER":
            state[1], state[2] = pc, budget
            return False
        elif name in ("JMP", "JZ"):
            target = a | (b << 8)
            if name == "JMP" or r[d] == 0:
                if target <= here:
                    budget -= 1
                    if budget < 0:
                        raise Fault("loop budget exhausted", t, here)
                pc = target
        elif name == "RET":
            out[t] = r[d]
            return True
