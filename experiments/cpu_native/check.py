"""Compare the native prototype with SynBit's CPU backend on random programs.

    python check.py [--programs 600] [--seed 1]

Every opcode the prototype translates appears, with branches, loops that can run
out of budget and accesses that can go out of bounds. Return values, arrays and
fault messages must match bit for bit. A mismatch where every differing word is a
NaN on both sides is counted apart: which NaN comes out of an operation on two
NaNs depends on the operand order the C compiler picked.
"""
import argparse
import random

import numpy as np

import native
import synbit
from synbit.isa import CODE, Program, pack

SPECIAL = [0, 1, 2, 3, 7, 31, 32, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFF, 0xFFFFFFFE,
           0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x00000001, 0x4F000000,
           0x4F800000, 0xCF000000, 0x34000000, 100, 1000003]
BINARY = ["ADD", "SUB", "MUL", "IDIV", "IMOD", "UDIV", "UMOD", "FADD", "FSUB", "FMUL", "FDIV", "EQ", "NE",
          "ILT", "ILE", "ULT", "ULE", "FEQ", "FNE", "FLT", "FLE", "AND", "OR", "XOR", "SHL", "SHR", "SAR"]
UNARY = ["MOV", "NOT", "FNEG", "I2F", "U2F", "F2I", "F2U", "SQRT"]
REGS, WORDS = 12, 64


def program(rng):
    """Registers: r0 thread, r1 scalar, r2..r11 scratch. Arrays: 0 read-only, 1 i32 and 2 u32 written."""
    consts = SPECIAL + [rng.getrandbits(32) for _ in range(8)]
    code = [pack("CONST", r, rng.randrange(len(consts))) for r in range(2, REGS)]
    length = rng.randrange(6, 40)
    body_start = len(code)
    end = body_start + length
    for pc in range(body_start, end):
        d, a, b = rng.randrange(2, REGS), rng.randrange(REGS), rng.randrange(REGS)
        kind = rng.choices(("binary", "unary", "const", "load", "write", "len", "jz", "jmp", "ret"),
                           (50, 15, 8, 8, 8, 2, 7, 2, 1))[0]
        if kind == "binary":
            code.append(pack(rng.choice(BINARY), d, a, b))
        elif kind == "unary":
            code.append(pack(rng.choice(UNARY), d, a))
        elif kind == "const":
            code.append(pack("CONST", d, rng.randrange(len(consts))))
        elif kind == "len":
            code.append(pack("LEN", d, rng.randrange(3)))
        elif kind in ("load", "write"):
            index = 0 if rng.random() < 0.9 else b
            if kind == "load":
                code.append(pack("LOAD", d, rng.randrange(3), index if rng.random() < 0.8 else b))
            else:
                op = rng.choice(("STORE", "ATOMIC_ADD", "ATOMIC_MIN", "ATOMIC_MAX"))
                code.append(pack(op, a, rng.choice((1, 2)), index))
        elif kind == "ret":
            code.append(pack("RET", a))
        else:
            target = rng.randrange(body_start, end + 1)
            code.append(CODE["JZ" if kind == "jz" else "JMP"] | ((a if kind == "jz" else 0) << 8) | (target << 16))
    code.append(pack("RET", rng.randrange(REGS)))
    return Program(code=code, consts=consts, n_regs=REGS, scalars=["i32"], arrays=["u32", "i32", "u32"],
                   returns="u32", budget=rng.choice((0, 3, 50)))


def nested_program(rng):
    """Like program(), but the jumps nest as in compiled code (ifs, loops, break, continue), which
    is the only kind the ispc modes take. Conditions come from the thread number or from values
    equal in all threads, and loops mix both kinds of exit. Registers are reused on purpose."""
    consts = SPECIAL + [rng.getrandbits(32) for _ in range(8)]
    code = [pack("CONST", r, rng.randrange(len(consts))) for r in range(3, REGS)]
    code.append(pack("AND", 2, 0, 3))  # differs between threads, small
    code[0] = pack("CONST", 3, SPECIAL.index(7))
    jump = lambda name, reg, target: CODE[name] | reg << 8 | target << 16
    any_reg = lambda: rng.choice((0, 1, 2, rng.randrange(3, REGS)))

    def straight():
        d, a, b = rng.randrange(4, REGS), any_reg(), any_reg()
        kind = rng.choices(("binary", "unary", "const", "load", "write", "len"), (55, 15, 10, 8, 8, 2))[0]
        if kind == "binary":
            code.append(pack(rng.choice(BINARY), d, a, b))
        elif kind == "unary":
            code.append(pack(rng.choice(UNARY), d, a))
        elif kind == "const":
            code.append(pack("CONST", d, rng.randrange(len(consts))))
        elif kind == "len":
            code.append(pack("LEN", d, rng.randrange(3)))
        elif kind == "write":
            code.append(pack(rng.choice(("STORE", "ATOMIC_ADD", "ATOMIC_MIN", "ATOMIC_MAX")), a, rng.choice((1, 2)), 0))
        else:
            if rng.random() < 0.8:  # an index in range, often equal in all threads
                code.append(pack("AND", d, b, 3))
                b = d
            code.append(pack("LOAD", d, 0, b))

    def test():
        """A register to branch on."""
        d = rng.randrange(4, REGS)
        code.append(pack(rng.choice(("ULT", "EQ", "NE", "ILT", "FLT")), d, any_reg(), any_reg()))
        return d

    def body(depth, exits):
        for _ in range(rng.randrange(1, 5)):
            shape = rng.choices(("straight", "if", "loop", "exit", "ret"), (60, 15 * depth, 12 * depth, 12, 1))[0]
            if shape == "straight" or (shape == "exit" and exits is None):
                straight()
            elif shape == "ret":
                skip = test()
                at = len(code)
                code.extend([0, pack("RET", any_reg())])
                code[at] = jump("JZ", skip, len(code))
            elif shape == "exit":
                reg, at = test(), len(code)
                code.append(0)
                exits.append((at, reg, rng.random() < 0.6))
            elif shape == "if":
                reg, at = test(), len(code)
                code.append(0)
                body(depth - 1, exits)
                if rng.random() < 0.5:
                    over = len(code)
                    code.append(0)
                    code[at] = jump("JZ", reg, len(code))
                    body(depth - 1, exits)
                    code[over] = jump("JMP", 0, len(code))
                else:
                    code[at] = jump("JZ", reg, len(code))
            else:
                inner, start = [], len(code)
                counter = rng.randrange(4, REGS)
                straight()
                code.append(pack("ADD", counter, counter, rng.randrange(3, REGS)))
                reg, at = test(), len(code)
                code.append(0)
                inner.append((at, reg, True))
                body(depth - 1, inner)
                if rng.random() < 0.3:
                    code.append(jump("JZ", test(), start))  # falls out of the loop otherwise
                else:
                    code.append(jump("JMP", 0, start))
                for at, reg, leaves in inner:
                    code[at] = jump("JZ", reg, len(code) if leaves else start)
                straight()

    body(3, None)
    code.append(pack("RET", rng.randrange(REGS)))
    return Program(code=code, consts=consts, n_regs=REGS, scalars=["i32"], arrays=["u32", "i32", "u32"],
                   returns="u32", budget=rng.choice((0, 3, 50, 400)))


def nests(p):
    try:
        native.ispc.tree(p)
    except native.ispc.Unstructured:
        return False
    return True


def attempt(run, p, n, scalar, data):
    arrays = [a.copy() for a in data]
    try:
        out = run(p, n, scalars=[scalar], arrays=arrays, backend="cpu")
        return None, [out, *arrays]
    except Exception as fault:
        return f"{type(fault).__name__}: {fault}", arrays


def only_nan(x, y):
    differ = x != y
    return bool(np.isnan(x[differ].view(np.float32)).all() and np.isnan(y[differ].view(np.float32)).all())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--programs", type=int, default=600)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--modes", nargs="*", default=native.MODES, choices=native.MODES)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    count = {"runs": 0, "faults": 0, "nan_only": 0, "together": 0, "nested": 0, "mismatch": 0}
    for number in range(args.programs):
        p = (nested_program if number % 2 else program)(rng)
        n = rng.choice((1, 5, 8, 13, 64))
        scalar = rng.randrange(-5, 100)
        data = [np.array([rng.choice(SPECIAL) if rng.random() < 0.5 else rng.getrandbits(32)
                          for _ in range(WORDS)], np.uint32) for _ in range(3)]
        expected = attempt(synbit.run, p, n, scalar, data)
        modes = [m for m in args.modes if m == "scalar" or native.independent(p)]
        for mode in modes:
            got = attempt(lambda *a, **k: native.run(*a, mode=mode, **k), p, n, scalar, data)
            count["runs"] += 1
            count["together"] += mode != "scalar"
            count["nested"] += mode in native.ispc.WIDTHS and nests(p)
            count["faults"] += expected[0] is not None
            same = got[0] == expected[0] and all(np.array_equal(x, y) for x, y in zip(got[1], expected[1]))
            if same:
                continue
            if got[0] == expected[0] and all(only_nan(x, y) for x, y in zip(got[1], expected[1])):
                count["nan_only"] += 1
                continue
            count["mismatch"] += 1
            if count["mismatch"] <= 5:
                print(f"program {number} {mode} n={n}: expected {expected[0]!r}, got {got[0]!r}")
                for x, y in zip(got[1], expected[1]) if got[0] == expected[0] else ():
                    for i in np.nonzero(x != y)[0][:3]:
                        print(f"  word {i}: native {x[i]:#010x} interpreter {y[i]:#010x}")
    print({**count, "false_alarms": native.false_alarms})
    raise SystemExit(1 if count["mismatch"] else 0)


if __name__ == "__main__":
    main()
